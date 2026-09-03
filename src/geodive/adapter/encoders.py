"""Provide the role-aware image encoder registry and normalization constants."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from geodive.adapter.checkpoint import CheckpointSpec, load_checkpoint_payload, map_state_dict
from geodive.adapter.lora import activate_adapter, inject
from geodive.bounds.heads import SizeAwareBound

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SATELLITE_MEAN = [0.430, 0.411, 0.296]
SATELLITE_STD = [0.213, 0.156, 0.143]
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
ROLES = {"gallery", "query"}


@dataclass(frozen=True)
class EncoderRegistryEntry:
    """Bind one encoder factory to its exact normalization catalog."""

    factory: type
    normalizations: Mapping[str, tuple[list[float], list[float]]]


class ImageEncoder(Protocol):
    """Describe the encoder interface consumed by cache and evaluation stages."""

    name: str
    embed_dim: int
    device: torch.device

    def preprocess(self, image: Image.Image) -> torch.Tensor: ...

    def encode(self, images: torch.Tensor, role: str = "query") -> torch.Tensor: ...

    def encode_text(self, texts: Sequence[str]) -> torch.Tensor | None: ...


def _validate_role(role: str) -> str:
    if role not in ROLES:
        raise ValueError(f"role: expected gallery or query, got {role!r}")
    return role


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_gpu_math(device: str | torch.device) -> None:
    """Select the CUDA float32 tensor-core policy used for image encoding."""
    if torch.device(device).type != "cuda":
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def get_normalization(backbone_name: str) -> tuple[list[float], list[float]]:
    """Return the exact normalization registered for a supported backbone."""
    for entry in ENCODER_REGISTRY.values():
        if backbone_name in entry.normalizations:
            return entry.normalizations[backbone_name]
    raise ValueError(f"backbone_name: expected registered model name, got {backbone_name!r}")


def _build_transform(image_size: int, backbone_name: str):
    import torchvision.transforms as transforms

    mean, std = get_normalization(backbone_name)
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def _global_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
    outputs = backbone(pixel_values=images)
    features = getattr(outputs, "pooler_output", None)
    return outputs.last_hidden_state[:, 0] if features is None else features


def _build_checkpoint_backbone(spec: CheckpointSpec) -> nn.Module:
    if spec.model_name == "geodive/tiny-patch16":
        return TinyVisionBackbone(spec.embed_dim)
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(spec.model_name, trust_remote_code=True)
    return AutoModel.from_config(config, trust_remote_code=True)


class _TinyPatchEmbeddings(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, hidden, kernel_size=16, stride=16)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.projection(images).flatten(2).transpose(1, 2)


class TinyVisionBackbone(nn.Module):
    """Provide a small DINO-shaped backbone for structural CPU runs."""

    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=int(hidden_size), num_register_tokens=0)
        self.embeddings = nn.Module()
        self.embeddings.patch_embeddings = _TinyPatchEmbeddings(int(hidden_size))
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)
        self.up_proj = nn.Linear(hidden_size, 2 * hidden_size)
        self.down_proj = nn.Linear(2 * hidden_size, hidden_size)

    def forward(self, pixel_values: torch.Tensor):
        patches = self.embeddings.patch_embeddings(pixel_values)
        pooled = patches.mean(1)
        attention = (self.q_proj(pooled) + self.k_proj(pooled) + self.v_proj(pooled)) / 3.0
        pooled = self.down_proj(torch.relu(self.up_proj(self.o_proj(attention))))
        hidden = torch.cat([pooled.unsqueeze(1), patches], dim=1)
        return SimpleNamespace(pooler_output=pooled, last_hidden_state=hidden)


class CheckpointModel(nn.Module):
    """Construct the slim checkpoint model over one frozen DINOv3 backbone."""

    def __init__(self, hparams: Mapping[str, Any], *, backbone: nn.Module | None = None) -> None:
        super().__init__()
        self.spec = CheckpointSpec.from_hparams(hparams)
        self.backbone = backbone if backbone is not None else _build_checkpoint_backbone(self.spec)
        hidden = int(getattr(getattr(self.backbone, "config", None), "hidden_size", 0))
        if hidden <= 0:
            raise ValueError(f"backbone.hidden_size: expected positive integer, got {hidden}")
        self.projection = self._projection(hidden, self.spec.embed_dim)
        self.bound_head = self._bound_head()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        if self.spec.lora is not None:
            self._inject_adapters()

    def _bound_head(self) -> nn.Module | None:
        if self.spec.bound_head is None:
            return None
        hidden = int(self.spec.bound_head.get("hidden", 256))
        return SizeAwareBound(self.spec.embed_dim, hidden=hidden, feature="logn")

    @staticmethod
    def _projection(hidden: int, embed_dim: int) -> nn.Module | None:
        if hidden == embed_dim:
            return None
        return nn.Sequential(nn.Linear(hidden, embed_dim), nn.ReLU(inplace=True), nn.Linear(embed_dim, embed_dim))

    def _inject_adapters(self) -> None:
        config = self.spec.lora
        if config is None:
            raise ValueError("lora: expected configured adapter, got none")
        for adapter in self.spec.adapter_names:
            inject(
                self.backbone,
                config["targets"],
                rank=config["rank"],
                alpha=config["alpha"],
                dropout=config["dropout"],
                adapter=adapter,
            )

    def _select_role(self, role: str) -> None:
        role = _validate_role(role)
        if self.spec.lora is not None:
            activate_adapter(self.backbone, role)

    def encode_image(self, images: torch.Tensor, role: str = "query") -> torch.Tensor:
        """Return normalized global embeddings using the requested adapter role."""
        self._select_role(role)
        features = _global_features(self.backbone, images)
        embeddings = self.projection(features) if self.projection is not None else features
        return F.normalize(embeddings, dim=-1)

    def bound(self, query: torch.Tensor, tile: torch.Tensor, subtree_size: torch.Tensor) -> torch.Tensor:
        """Return the optional joint upper-bound prediction."""
        if self.bound_head is None:
            raise ValueError("bound_head: expected enabled head, got disabled")
        return self.bound_head.sim_upper(query, tile, subtree_size)

    def expected_patch_count(self, images: torch.Tensor) -> int | None:
        """Infer the patch grid from the loaded backbone convolution."""
        embeddings = getattr(self.backbone, "embeddings", None)
        patch_layer = getattr(embeddings, "patch_embeddings", None)
        convolution = patch_layer if isinstance(patch_layer, nn.Conv2d) else getattr(patch_layer, "projection", None)
        if not isinstance(convolution, nn.Conv2d):
            return None
        patch_h, patch_w = map(int, convolution.kernel_size)
        height, width = map(int, images.shape[-2:])
        if height % patch_h or width % patch_w:
            raise ValueError(f"images.shape: expected dimensions divisible by {(patch_h, patch_w)}, got {(height, width)}")
        return (height // patch_h) * (width // patch_w)

    def encode_with_patches(
        self,
        images: torch.Tensor,
        role: str = "query",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized global and raw patch embeddings from one forward."""
        self._select_role(role)
        outputs = self.backbone(pixel_values=images)
        hidden = outputs.last_hidden_state
        features = getattr(outputs, "pooler_output", None)
        features = hidden[:, 0] if features is None else features
        register_count = int(getattr(getattr(self.backbone, "config", None), "num_register_tokens", 0))
        patches = hidden[:, 1 + register_count :]
        expected = self.expected_patch_count(images)
        if expected is not None and patches.shape[1] != expected:
            raise ValueError(f"patches.shape[1]: expected {expected}, got {patches.shape[1]}")
        embeddings = self.projection(features) if self.projection is not None else features
        return F.normalize(embeddings, dim=-1), patches


class CheckpointEncoder:
    """Expose a slim checkpoint model through the role-aware encoder contract."""

    def __init__(
        self,
        checkpoint: str,
        image_size: int = 224,
        device: str | torch.device | None = None,
    ) -> None:
        payload = load_checkpoint_payload(checkpoint)
        self.device = _resolve_device(device)
        configure_gpu_math(self.device)
        self.model = CheckpointModel(payload["hyper_parameters"])
        self.model.load_state_dict(map_state_dict(payload["state_dict"]), strict=True)
        self.model.eval().to(self.device)
        self.backbone_name = self.model.spec.model_name
        self.name = f"checkpoint:{Path(checkpoint).stem}:{self.backbone_name}"
        self.embed_dim = self.model.spec.embed_dim
        self._preprocess = _build_transform(image_size, self.backbone_name)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        *,
        backbone_name: str,
        embed_dim: int,
        image_size: int = 224,
        device: str | torch.device = "cpu",
    ) -> "CheckpointEncoder":
        """Wrap an already-built model for local tests and embedded callers."""
        instance = cls.__new__(cls)
        instance.device = torch.device(device)
        configure_gpu_math(instance.device)
        instance.model = model.eval().to(instance.device)
        instance.backbone_name = backbone_name
        instance.name = f"checkpoint:model:{backbone_name}"
        instance.embed_dim = int(embed_dim)
        instance._preprocess = _build_transform(image_size, backbone_name)
        return instance

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self._preprocess(image)

    @torch.inference_mode()
    def encode(self, images: torch.Tensor, role: str = "query") -> torch.Tensor:
        role = _validate_role(role)
        features = self.model.encode_image(images.to(self.device, non_blocking=True), role=role).float()
        return F.normalize(features, dim=-1)

    def encode_text(self, texts: Sequence[str]) -> None:
        return None


class Dinov3Encoder:
    """Wrap a frozen Hugging Face DINOv3 image backbone."""

    def __init__(
        self,
        model_name: str = "facebook/dinov3-vitl16-pretrain-sat493m",
        image_size: int = 224,
        device: str | torch.device | None = None,
    ) -> None:
        from transformers import AutoModel

        self.device = _resolve_device(device)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).eval().to(self.device)
        self.name = f"dinov3:{model_name}:frozen"
        self.embed_dim = int(self.model.config.hidden_size)
        self._preprocess = _build_transform(image_size, model_name)

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self._preprocess(image)

    @torch.inference_mode()
    def encode(self, images: torch.Tensor, role: str = "query") -> torch.Tensor:
        _validate_role(role)
        features = _global_features(self.model, images.to(self.device, non_blocking=True))
        return F.normalize(features.float(), dim=-1)

    def encode_text(self, texts: Sequence[str]) -> None:
        return None


class Dinov2Encoder:
    """Wrap a frozen DINOv2 model from Torch Hub or Hugging Face."""

    def __init__(
        self,
        model_name: str = "dinov2_vitl14",
        image_size: int = 224,
        source: str = "torch_hub",
        device: str | torch.device | None = None,
    ) -> None:
        self.device = _resolve_device(device)
        self.source = source
        self.model = self._load(model_name, source).eval().to(self.device)
        self.name = f"dinov2:{model_name}:frozen"
        config_dim = getattr(getattr(self.model, "config", None), "hidden_size", 0)
        self.embed_dim = int(getattr(self.model, "embed_dim", 0) or config_dim)
        self._preprocess = _build_transform(image_size, model_name)

    @staticmethod
    def _load(model_name: str, source: str) -> nn.Module:
        if source == "torch_hub":
            return torch.hub.load("facebookresearch/dinov2", model_name, trust_repo=True)
        if source in {"hf", "hugging_face"}:
            from transformers import AutoModel

            return AutoModel.from_pretrained(model_name, trust_remote_code=True)
        raise ValueError(f"source: expected torch_hub or hf, got {source!r}")

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self._preprocess(image)

    @torch.inference_mode()
    def encode(self, images: torch.Tensor, role: str = "query") -> torch.Tensor:
        _validate_role(role)
        images = images.to(self.device, non_blocking=True)
        if self.source == "torch_hub":
            features = self.model(images)
        else:
            features = _global_features(self.model, images)
        return F.normalize(features.float(), dim=-1)

    def encode_text(self, texts: Sequence[str]) -> None:
        return None


class OpenClipEncoder:
    """Wrap OpenCLIP image and text towers with native preprocessing."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        checkpoint: str | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        import open_clip

        self.device = _resolve_device(device)
        weights = self._resolve_weights(pretrained, checkpoint)
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=weights)
        self.model = model.eval().to(self.device)
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(model_name)
        self.name = f"open_clip:{model_name}:{checkpoint or pretrained}"
        dummy = preprocess(Image.new("RGB", (64, 64))).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            self.embed_dim = int(self.model.encode_image(dummy).shape[-1])

    @staticmethod
    def _resolve_weights(pretrained: str, checkpoint: str | None) -> str:
        if checkpoint is None:
            return pretrained
        if "::" in checkpoint:
            from huggingface_hub import hf_hub_download

            repository, filename = checkpoint.split("::", 1)
            return hf_hub_download(repo_id=repository, filename=filename)
        if not Path(checkpoint).is_file():
            raise ValueError(f"checkpoint: expected local path or repo::file, got {checkpoint!r}")
        return checkpoint

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        return self._preprocess(image)

    @torch.inference_mode()
    def encode(self, images: torch.Tensor, role: str = "query") -> torch.Tensor:
        _validate_role(role)
        features = self.model.encode_image(images.to(self.device, non_blocking=True)).float()
        return F.normalize(features, dim=-1)

    @torch.inference_mode()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        tokens = self._tokenizer(list(texts)).to(self.device)
        return F.normalize(self.model.encode_text(tokens).float(), dim=-1)


ENCODER_REGISTRY: dict[str, EncoderRegistryEntry] = {
    "checkpoint": EncoderRegistryEntry(CheckpointEncoder, {
        "geodive/tiny-patch16": (IMAGENET_MEAN, IMAGENET_STD),
        "dinov3_sat_vitl16": (SATELLITE_MEAN, SATELLITE_STD),
        "facebook/dinov3-vitl16-pretrain-sat493m": (SATELLITE_MEAN, SATELLITE_STD),
        "facebook/dinov3-vitl16-pretrain-lvd1689m": (IMAGENET_MEAN, IMAGENET_STD),
    }),
    "dinov2": EncoderRegistryEntry(Dinov2Encoder, {
        "dinov2_vitl14": (IMAGENET_MEAN, IMAGENET_STD),
        "facebook/dinov2-large": (IMAGENET_MEAN, IMAGENET_STD),
    }),
    "dinov3": EncoderRegistryEntry(Dinov3Encoder, {
        "facebook/dinov3-vitl16-pretrain-sat493m": (SATELLITE_MEAN, SATELLITE_STD),
        "facebook/dinov3-vitl16-pretrain-lvd1689m": (IMAGENET_MEAN, IMAGENET_STD),
    }),
    "open_clip": EncoderRegistryEntry(OpenClipEncoder, {
        "ViT-B-32": (CLIP_MEAN, CLIP_STD),
        "ViT-L-14": (CLIP_MEAN, CLIP_STD),
        "ViT-SO400M-14-SigLIP2": (CLIP_MEAN, CLIP_STD),
    }),
}


def build_encoder(spec: Mapping[str, Any], device: str | torch.device | None = None) -> ImageEncoder:
    """Build one registered encoder from a strict mapping."""
    if not isinstance(spec, Mapping):
        raise ValueError(f"encoder: expected mapping, got {type(spec).__name__}")
    values = dict(spec)
    encoder_type = values.pop("type", None)
    if encoder_type not in ENCODER_REGISTRY:
        raise ValueError(f"encoder.type: expected one of {sorted(ENCODER_REGISTRY)!r}, got {encoder_type!r}")
    configured = values.pop("device", None)
    configured_device = device if device is not None else configured
    return ENCODER_REGISTRY[encoder_type].factory(device=configured_device, **values)


__all__ = [
    "CLIP_MEAN",
    "CLIP_STD",
    "CheckpointEncoder",
    "CheckpointModel",
    "Dinov2Encoder",
    "Dinov3Encoder",
    "ENCODER_REGISTRY",
    "EncoderRegistryEntry",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ImageEncoder",
    "OpenClipEncoder",
    "SATELLITE_MEAN",
    "SATELLITE_STD",
    "TinyVisionBackbone",
    "build_encoder",
    "configure_gpu_math",
    "get_normalization",
]

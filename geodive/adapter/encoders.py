"""Provide the role-aware image encoder registry and normalization constants."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from geodive.adapter.checkpoint import CheckpointSpec, load_checkpoint_payload, map_state_dict
from geodive.adapter.lora import activate_adapter, inject
from geodive.bounds.heads import SizeAwareBound
from geodive.io import sha256_file

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SATELLITE_MEAN = [0.430, 0.411, 0.296]
SATELLITE_STD = [0.213, 0.156, 0.143]
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
ROLES = {"gallery", "query"}
BACKBONE_ALIASES: dict[str, str] = {}
BACKBONE_FACTORIES: dict[str, type[nn.Module]] = {}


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


def backbone_factory(model_name: str) -> type[nn.Module] | None:
    """Resolve a local backbone by its registered model identifier."""
    factory = BACKBONE_FACTORIES.get(model_name)
    if model_name.partition("/")[0] == __package__.partition(".")[0] and factory is None:
        raise ValueError(f"model.backbone: expected registered model, got unknown backbone {model_name!r}")
    return factory


def build_backbone(model_name: str, embed_dim: int, *, pretrained: bool) -> nn.Module:
    """Build a registered local backbone or a Transformers model."""
    factory = backbone_factory(model_name)
    if factory is not None:
        return factory(embed_dim)
    from transformers import AutoConfig, AutoModel

    if pretrained:
        return AutoModel.from_pretrained(model_name, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    return AutoModel.from_config(config, trust_remote_code=True)


class CheckpointModel(nn.Module):
    """Construct the slim checkpoint model over one frozen DINOv3 backbone."""

    def __init__(self, hparams: Mapping[str, Any], *, backbone: nn.Module | None = None) -> None:
        super().__init__()
        self.spec = CheckpointSpec.from_hparams(hparams)
        self.backbone = (
            backbone
            if backbone is not None
            else build_backbone(
                self.spec.model_name,
                self.spec.embed_dim,
                pretrained=False,
            )
        )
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
        # The bound-head constructor uses width 256 when metadata omits hidden.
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
        """Return the optional inference-time upper-bound prediction."""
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
            raise ValueError(
                f"images.shape: expected dimensions divisible by {(patch_h, patch_w)}, got {(height, width)}"
            )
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
        digest = sha256_file(checkpoint)
        self.name = f"checkpoint:{Path(checkpoint).stem}:{self.backbone_name}:sha256={digest}:size={image_size}"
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
        instance.name = f"checkpoint:model:{backbone_name}:size={image_size}"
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
        weight_identity = sha256_file(weights) if Path(weights).is_file() else weights
        self.name = f"open_clip:{model_name}:{weight_identity}"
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
    "checkpoint": EncoderRegistryEntry(
        CheckpointEncoder,
        {
            "dinov3_sat_vitl16": (SATELLITE_MEAN, SATELLITE_STD),
            "facebook/dinov3-vitl16-pretrain-sat493m": (SATELLITE_MEAN, SATELLITE_STD),
            "facebook/dinov3-vitl16-pretrain-lvd1689m": (IMAGENET_MEAN, IMAGENET_STD),
        },
    ),
    "open_clip": EncoderRegistryEntry(
        OpenClipEncoder,
        {
            "ViT-B-32": (CLIP_MEAN, CLIP_STD),
            "ViT-L-14": (CLIP_MEAN, CLIP_STD),
            "ViT-SO400M-14-SigLIP2": (CLIP_MEAN, CLIP_STD),
        },
    ),
}


if find_spec("geodive.adapter.tiny") is not None:
    from geodive.adapter import tiny

    BACKBONE_ALIASES.update(tiny.BACKBONE_ALIASES)
    BACKBONE_FACTORIES[tiny.MODEL_NAME] = tiny.TinyVisionBackbone
    ENCODER_REGISTRY["checkpoint"] = EncoderRegistryEntry(
        CheckpointEncoder,
        {
            tiny.MODEL_NAME: (IMAGENET_MEAN, IMAGENET_STD),
            **ENCODER_REGISTRY["checkpoint"].normalizations,
        },
    )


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
    "ENCODER_REGISTRY",
    "EncoderRegistryEntry",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ImageEncoder",
    "OpenClipEncoder",
    "SATELLITE_MEAN",
    "SATELLITE_STD",
    "backbone_factory",
    "build_backbone",
    "build_encoder",
    "configure_gpu_math",
    "get_normalization",
]

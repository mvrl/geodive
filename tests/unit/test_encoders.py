"""Test encoder registry, normalization, and role dispatch without downloads."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from geodive.adapter.checkpoint import export_model_state
from geodive.adapter.encoders import (
    CLIP_MEAN,
    CLIP_STD,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SATELLITE_MEAN,
    SATELLITE_STD,
    CheckpointEncoder,
    CheckpointModel,
    EncoderRegistryEntry,
    build_encoder,
    configure_gpu_math,
    get_normalization,
)
from geodive.adapter.model import checkpoint_hparams
from geodive.data.crops import crop_with_padding

FIXTURES = Path(__file__).parents[1] / "fixtures"


class RoleModel(nn.Module):
    """Record role dispatch while returning normalized features."""

    def __init__(self) -> None:
        super().__init__()
        self.roles: list[str] = []

    def encode_image(self, images: torch.Tensor, role: str = "query") -> torch.Tensor:
        self.roles.append(role)
        sign = 1.0 if role == "gallery" else -1.0
        return torch.full((images.shape[0], 3), sign)


class GoldenBackbone(nn.Module):
    """Expose deterministic synthetic-width features for forward parity."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1024, num_register_tokens=0)

    def forward(self, pixel_values: torch.Tensor):
        features = pixel_values.reshape(pixel_values.shape[0], -1)[:, :1024]
        return SimpleNamespace(pooler_output=features, last_hidden_state=features.unsqueeze(1))


def _digest(value: np.ndarray) -> str:
    return hashlib.sha256(value.tobytes()).hexdigest()


def _synthetic_tile() -> np.ndarray:
    yy, xx = np.indices((32, 48))
    return np.stack(
        ((7 * xx + 3 * yy) % 256, (5 * xx + 11) % 256, (9 * yy + 17) % 256),
        axis=-1,
    ).astype(np.uint8)


def test_normalization_constants_are_exact() -> None:
    assert get_normalization("facebook/dinov3-vitl16-pretrain-sat493m") == (
        SATELLITE_MEAN,
        SATELLITE_STD,
    )
    assert get_normalization("facebook/dinov3-vitl16-pretrain-lvd1689m") == (
        IMAGENET_MEAN,
        IMAGENET_STD,
    )
    assert get_normalization("ViT-B-32") == (CLIP_MEAN, CLIP_STD)
    assert get_normalization("dinov3_sat_vitl16") == (SATELLITE_MEAN, SATELLITE_STD)


def test_normalization_rejects_unregistered_substrings() -> None:
    with pytest.raises(ValueError, match="registered model name"):
        get_normalization("unregistered-sat493m-model")


def test_build_encoder_device_override_consumes_config_value(monkeypatch) -> None:
    class Probe:
        def __init__(self, *, device=None) -> None:
            self.device = device

    from geodive.adapter.encoders import ENCODER_REGISTRY

    monkeypatch.setitem(ENCODER_REGISTRY, "probe", EncoderRegistryEntry(Probe, {}))
    encoder = build_encoder({"type": "probe", "device": "cpu"}, device="mps")
    assert encoder.device == "mps"


def test_checkpoint_encoder_preserves_the_role_seam() -> None:
    model = RoleModel()
    encoder = CheckpointEncoder.from_model(
        model,
        backbone_name="facebook/dinov3-vitl16-pretrain-sat493m",
        embed_dim=3,
        image_size=8,
    )
    images = torch.zeros(2, 3, 8, 8)
    gallery = encoder.encode(images, role="gallery")
    query = encoder.encode(images, role="query")
    assert model.roles == ["gallery", "query"]
    expected = torch.full_like(gallery, 3.0 ** -0.5)
    torch.testing.assert_close(gallery, expected)
    torch.testing.assert_close(query, -expected)


def test_synthetic_preprocess_and_forward_match_source_golden() -> None:
    expected = json.loads((FIXTURES / "encode_goldens.json").read_text())
    hparams = json.loads((FIXTURES / "cropmid_final_hparams.json").read_text())
    crop = crop_with_padding(
        _synthetic_tile(), expected["bbox"], padding_frac=0.15,
        min_pad_px=4, tile_size=256, fill_value=SATELLITE_MEAN,
    )
    assert crop is not None
    assert list(crop.shape) == expected["crop_shape"]
    assert _digest(crop) == expected["crop_sha256"]
    model = CheckpointModel(hparams, backbone=GoldenBackbone()).eval()
    encoder = CheckpointEncoder.from_model(
        model, backbone_name=hparams["vision_config"]["model_name"],
        embed_dim=hparams["embed_dim"], image_size=224,
    )
    tensor = encoder.preprocess(Image.fromarray(crop).convert("RGB"))
    assert list(tensor.shape) == expected["preprocess_shape"]
    assert str(tensor.dtype) == expected["preprocess_dtype"]
    assert _digest(tensor.numpy()) == expected["preprocess_sha256"]
    output = encoder.encode(tensor.unsqueeze(0), role="query")[0]
    assert list(output.shape) == expected["forward_shape"]
    assert str(output.dtype) == expected["forward_dtype"]
    assert _digest(output.numpy()) == expected["forward_sha256"]
    for index, value in expected["forward_samples"].items():
        assert output[int(index)].item() == value


def test_exported_tiny_checkpoint_loads_through_runtime_and_hashes_content(
    tmp_path: Path,
) -> None:
    hparams = checkpoint_hparams(
        backbone="geodive/tiny-patch16", embed_dim=16,
        lora={"rank": 2, "alpha": 2.0, "dropout": 0.0, "targets": ["q"]},
        query_encoder="shared", bound=None,
    )
    model = CheckpointModel(hparams).eval()
    path = tmp_path / "released.ckpt"
    export_model_state(model.state_dict(), hparams, path)
    first = CheckpointEncoder(str(path), image_size=32, device="cpu")
    tensor = first.preprocess(Image.fromarray(_synthetic_tile())).unsqueeze(0)
    output = first.encode(tensor, role="query")
    assert output.shape == (1, 16) and torch.isfinite(output).all()
    with torch.no_grad():
        model.backbone.q_proj.weight[0, 0].add_(1.0)
    export_model_state(model.state_dict(), hparams, path, mode="replace")
    second = CheckpointEncoder(str(path), image_size=32, device="cpu")
    assert first.name != second.name


def test_cuda_math_policy_enables_float32_tensor_cores() -> None:
    previous = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_float32_matmul_precision(),
    )
    try:
        configure_gpu_math("cuda")
        assert torch.backends.cuda.matmul.allow_tf32
        assert torch.backends.cudnn.allow_tf32
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous[0]
        torch.backends.cudnn.allow_tf32 = previous[1]
        torch.set_float32_matmul_precision(previous[2])


def test_tiny_backbone_keeps_compatibility_alias_and_normalization() -> None:
    from geodive.adapter.encoders import TinyVisionBackbone
    from geodive.adapter.tiny import TinyVisionBackbone as ExtractedBackbone
    from geodive.adapter.model import resolve_backbone

    assert TinyVisionBackbone is ExtractedBackbone
    assert resolve_backbone("smoke") == "geodive/tiny-patch16"
    assert get_normalization("geodive/tiny-patch16") == (IMAGENET_MEAN, IMAGENET_STD)


def test_missing_tiny_backbone_fails_before_transformers_loading(monkeypatch) -> None:
    from geodive.adapter.encoders import BACKBONE_FACTORIES, build_backbone
    from geodive.adapter.model import resolve_backbone

    monkeypatch.delitem(BACKBONE_FACTORIES, "geodive/tiny-patch16")
    with pytest.raises(ValueError, match="unknown backbone 'geodive/tiny-patch16'"):
        resolve_backbone("geodive/tiny-patch16")
    with pytest.raises(ValueError, match="unknown backbone 'geodive/tiny-patch16'"):
        build_backbone("geodive/tiny-patch16", 16, pretrained=True)
    hparams = {"vision_config": {"model_name": "geodive/tiny-patch16"}, "embed_dim": 16}
    with pytest.raises(ValueError, match="unknown backbone 'geodive/tiny-patch16'"):
        CheckpointModel(hparams)

"""Test encoder registry, normalization, and role dispatch without downloads."""

from __future__ import annotations

import torch
import torch.nn as nn

from geodive.adapter.encoders import (
    CLIP_MEAN,
    CLIP_STD,
    ENCODER_REGISTRY,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SATELLITE_MEAN,
    SATELLITE_STD,
    CheckpointEncoder,
    OpenClipEncoder,
    get_normalization,
)


class RoleModel(nn.Module):
    """Record role dispatch while returning normalized features."""

    def __init__(self) -> None:
        super().__init__()
        self.roles: list[str] = []

    def encode_image(self, images: torch.Tensor, role: str = "query") -> torch.Tensor:
        self.roles.append(role)
        sign = 1.0 if role == "gallery" else -1.0
        return torch.full((images.shape[0], 3), sign)


def test_registry_has_only_paper_encoder_families() -> None:
    assert set(ENCODER_REGISTRY) == {"checkpoint", "dinov2", "dinov3", "open_clip"}
    assert callable(OpenClipEncoder.encode_text)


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
    assert torch.equal(gallery, torch.ones_like(gallery))
    assert torch.equal(query, -torch.ones_like(query))

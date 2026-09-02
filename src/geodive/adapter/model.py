"""Provide the frozen-backbone adapter and optional joint bound head."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from geodive.adapter.encoders import CheckpointModel, TinyVisionBackbone

_BACKBONES = {
    "dinov3_sat_vitl16": "facebook/dinov3-vitl16-pretrain-sat493m",
    "smoke": "geodive/tiny-patch16",
}
_TARGETS = {
    "q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj",
    "up": "up_proj", "down": "down_proj",
}


def resolve_backbone(name: str) -> str:
    """Resolve a maintained encoder alias to its model identifier."""
    if name in _BACKBONES:
        return _BACKBONES[name]
    if "/" in name:
        return name
    raise ValueError(f"model.backbone: expected maintained alias or model id, got {name!r}")


def resolve_targets(targets: Sequence[str]) -> tuple[str, ...]:
    """Expand concise LoRA target names to DINO module suffixes."""
    output = tuple(_TARGETS.get(target, target) for target in targets)
    if len(set(output)) != len(output):
        raise ValueError(f"model.lora.targets: expected unique suffixes, got {list(targets)!r}")
    return output


def checkpoint_hparams(
    *, backbone: str, embed_dim: int, lora: Mapping[str, Any],
    query_encoder: str, bound: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build the slim constructor metadata used during and after training."""
    names = ["shared"] if query_encoder == "shared" else ["gallery", "query"]
    primary = names[0]
    lora_config = {
        "rank": int(lora["rank"]), "alpha": float(lora["alpha"]),
        "dropout": float(lora["dropout"]), "targets": list(resolve_targets(lora["targets"])),
    }
    output = {
        "vision_config": {
            "model_name": resolve_backbone(backbone), "model_type": "dinov3",
            "input_channels": 3, "embed_dim": int(embed_dim), "lora": lora_config,
        },
        "embed_dim": int(embed_dim), "query_encoder": query_encoder,
        "adapter_names": names, "primary_adapter": primary,
        "adapter_configs": {name: lora_config for name in names},
    }
    if bound is not None:
        output["bound_head"] = dict(bound)
    return output


class AdapterModel(CheckpointModel):
    """Train named LoRA adapters on one frozen image backbone."""

    def forward(self, images: torch.Tensor, *, role: str) -> torch.Tensor:
        return self.encode_image(images, role=role)


def build_adapter_model(
    hparams: Mapping[str, Any], *, pretrained: bool = True,
) -> AdapterModel:
    """Construct the configured adapter without duplicating its backbone."""
    model_name = str(hparams["vision_config"]["model_name"])
    if model_name == "geodive/tiny-patch16":
        backbone: nn.Module | None = TinyVisionBackbone(int(hparams["embed_dim"]))
    else:
        from transformers import AutoConfig, AutoModel

        if pretrained:
            backbone = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        else:
            config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
            backbone = AutoModel.from_config(config, trust_remote_code=True)
    return AdapterModel(hparams, backbone=backbone)


__all__ = [
    "AdapterModel", "build_adapter_model", "checkpoint_hparams",
    "resolve_backbone", "resolve_targets",
]

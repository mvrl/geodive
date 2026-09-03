"""Verify frozen source parity and adapter checkpoint behavior."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import pytest

from geodive.adapter.checkpoint import export_model_state, load_checkpoint_payload, map_state_dict
from geodive.adapter.encoders import CheckpointModel
from geodive.adapter.losses import (
    exact_descendant_s_star,
    one_way_infonce,
    pinball_loss,
    trapezoid_loss,
)
from geodive.adapter.lora import LoRALinear
from geodive.adapter.model import AdapterModel, checkpoint_hparams
from geodive.adapter.runner import _restore_best_state

FIXTURES = Path(__file__).parents[1] / "fixtures"


class ParityBackbone(nn.Module):
    """Expose one named DINO projection for LoRA parity."""

    def __init__(self, hidden: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, num_register_tokens=0)
        self.q_proj = nn.Linear(hidden, hidden)

    def forward(self, pixel_values: torch.Tensor):
        pooled = self.q_proj(pixel_values)
        return SimpleNamespace(pooler_output=pooled, last_hidden_state=pooled.unsqueeze(1))


class RoundTripBackbone(nn.Module):
    """Provide a deterministic fixture-width synthetic backbone."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1024, num_register_tokens=0)
        self.scale = nn.Parameter(torch.linspace(0.5, 1.5, 1024))

    def forward(self, pixel_values: torch.Tensor):
        pooled = pixel_values[:, :1] * self.scale
        return SimpleNamespace(pooler_output=pooled, last_hidden_state=pooled.unsqueeze(1))


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def test_infonce_duplicate_mask_is_bit_exact_to_source_lightning() -> None:
    expected = _load("old_infonce.json")
    result = one_way_infonce(
        torch.tensor(expected["queries"]), torch.tensor(expected["tiles"]),
        torch.tensor(expected["owners"]), expected["anchor_keys"],
        temperature=expected["temperature"], mask_duplicates=True,
    )
    assert torch.equal(result["logits"], torch.tensor(expected["masked_logits"]))
    assert result["loss"].item() == expected["loss"]
    assert result["accuracy"].item() == expected["accuracy"]


def test_lora_adapter_forward_is_bit_exact_to_source_boundclip() -> None:
    expected = _load("old_lora_forward.json")
    hparams = checkpoint_hparams(
        backbone="geodive/tiny-patch16", embed_dim=3,
        lora={"rank": expected["rank"], "alpha": expected["alpha"], "dropout": 0.0, "targets": ["q"]},
        query_encoder="shared", bound=None,
    )
    model = AdapterModel(hparams, backbone=ParityBackbone()).eval()
    layer = model.backbone.q_proj
    assert isinstance(layer, LoRALinear)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(expected["weight"]))
        layer.bias.copy_(torch.tensor(expected["bias"]))
        layer.lora_A.copy_(torch.tensor(expected["lora_a"]))
        layer.lora_B.copy_(torch.tensor(expected["lora_b"]))
    actual = model.encode_image(torch.tensor(expected["input"]), role="gallery")
    assert torch.equal(actual, torch.tensor(expected["output"]))


def test_separate_query_role_uses_two_named_adapters_on_one_backbone() -> None:
    hparams = checkpoint_hparams(
        backbone="geodive/tiny-patch16", embed_dim=3,
        lora={"rank": 1, "alpha": 1.0, "dropout": 0.0, "targets": ["q"]},
        query_encoder="separate", bound=None,
    )
    backbone = ParityBackbone()
    model = AdapterModel(hparams, backbone=backbone).eval()
    layer = model.backbone.q_proj
    assert model.backbone is backbone
    assert isinstance(layer, LoRALinear) and layer.adapters == ("gallery", "query")
    with torch.no_grad():
        layer.lora_A.fill_(1.0)
        layer.lora_B.fill_(0.5)
        layer.extra_lora_A["query"].fill_(1.0)
        layer.extra_lora_B["query"].fill_(-0.5)
    values = torch.tensor([[0.2, 0.4, 0.8]])
    assert not torch.equal(
        model.encode_image(values, role="gallery"),
        model.encode_image(values, role="query"),
    )


def test_released_checkpoint_export_reload_preserves_embeddings(tmp_path: Path) -> None:
    hparams = _load("cropmid_final_hparams.json")
    model = CheckpointModel(hparams, backbone=RoundTripBackbone()).eval()
    inputs = torch.tensor([[0.25], [-0.75]])
    expected = model.encode_image(inputs, role="gallery")
    path = tmp_path / "released.ckpt"
    export_model_state(model.state_dict(), hparams, path)
    payload = load_checkpoint_payload(path)
    loaded = CheckpointModel(payload["hyper_parameters"], backbone=RoundTripBackbone()).eval()
    loaded.load_state_dict(map_state_dict(payload["state_dict"]), strict=True)
    assert torch.equal(loaded.encode_image(inputs, role="gallery"), expected)


def test_best_checkpoint_is_restored_before_release(tmp_path: Path) -> None:
    module = nn.Linear(2, 1)
    with torch.no_grad():
        module.weight.fill_(1.0)
        module.bias.fill_(1.0)
    path = tmp_path / "best.ckpt"
    torch.save({"state_dict": module.state_dict()}, path)
    with torch.no_grad():
        module.weight.fill_(2.0)
        module.bias.fill_(2.0)
    trainer = SimpleNamespace(
        checkpoint_callback=SimpleNamespace(best_model_path=str(path)),
    )
    _restore_best_state(trainer, module)
    assert torch.equal(module.weight, torch.ones_like(module.weight))
    assert torch.equal(module.bias, torch.ones_like(module.bias))


def test_exact_targets_and_bound_losses_cover_both_objectives() -> None:
    query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    descendants = torch.tensor([[0.2, 0.8], [0.9, 0.1], [0.1, 0.7]])
    target = exact_descendant_s_star(query, descendants, torch.tensor([0, 0, 1]))
    assert torch.equal(target, torch.tensor([0.9, 0.7]))
    prediction = torch.tensor([0.8, 0.9])
    assert pinball_loss(prediction, target, 0.99).item() > 0
    assert trapezoid_loss(prediction, target).item() > 0


def test_joint_bound_checkpoint_rejects_non_logn_feature() -> None:
    hparams = checkpoint_hparams(
        backbone="geodive/tiny-patch16", embed_dim=3,
        lora={"rank": 1, "alpha": 1.0, "dropout": 0.0, "targets": ["q"]},
        query_encoder="shared", bound={"hidden": 4, "feature": "zoom"},
    )
    with pytest.raises(ValueError, match="bound_head.feature: expected logn"):
        CheckpointModel(hparams, backbone=ParityBackbone())

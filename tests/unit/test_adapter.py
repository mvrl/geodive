"""Test LoRA coverage and role-selected adapter behavior."""

from __future__ import annotations

import torch
import torch.nn as nn
import pytest

from geodive.adapter.checkpoint import CheckpointSpec
from geodive.adapter.lora import (
    LoRALinear,
    activate_adapter,
    inject,
    inject_lora,
    merge,
    validate_adapter_coverage,
)


class TinyModule(nn.Module):
    """Provide a named linear target for adapter tests."""

    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(2, 2, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.q_proj(inputs)


def _set_delta(layer: LoRALinear, adapter: str, value: float) -> None:
    adapter_a, adapter_b = layer.adapter_parameters(adapter)
    with torch.no_grad():
        adapter_a.fill_(1.0)
        adapter_b.fill_(value)


def test_inject_preserves_single_adapter_state_layout_and_coverage() -> None:
    module = TinyModule()
    inject(module, ["q_proj"], rank=1, alpha=1.0, adapter="shared")
    assert validate_adapter_coverage(module, ["shared"]) == 1
    assert isinstance(module.q_proj, LoRALinear)
    assert set(module.state_dict()) == {"q_proj.weight", "q_proj.lora_A", "q_proj.lora_B"}


def test_released_inject_signature_remains_available() -> None:
    module = TinyModule()
    inject_lora(module, ["q_proj"], r=1, alpha=2.0, dropout=0.0)
    assert isinstance(module.q_proj, LoRALinear)


def test_shared_adapter_is_used_for_both_roles() -> None:
    module = TinyModule()
    inject(module, ["q_proj"], rank=1, alpha=1.0, adapter="shared")
    _set_delta(module.q_proj, "shared", 0.25)
    inputs = torch.tensor([[1.0, 2.0]])
    activate_adapter(module, "gallery")
    gallery = module(inputs)
    activate_adapter(module, "query")
    assert torch.equal(gallery, module(inputs))


def test_separate_adapters_select_by_role_and_merge_exactly() -> None:
    module = TinyModule()
    with torch.no_grad():
        module.q_proj.weight.zero_()
    inject(module, ["q_proj"], rank=1, alpha=1.0, adapter="gallery")
    inject(module, ["q_proj"], rank=1, alpha=1.0, adapter="query")
    assert validate_adapter_coverage(module, ["gallery", "query"]) == 1
    _set_delta(module.q_proj, "gallery", 0.25)
    _set_delta(module.q_proj, "query", 0.75)
    inputs = torch.tensor([[1.0, 2.0]])
    activate_adapter(module, "gallery")
    gallery = module(inputs)
    activate_adapter(module, "query")
    query = module(inputs)
    assert not torch.equal(gallery, query)
    assert torch.equal(gallery, torch.full((1, 2), 0.75))
    assert torch.equal(query, torch.full((1, 2), 2.25))
    assert merge(module, "query") == 1
    assert torch.equal(module(inputs), query)


def test_separate_checkpoint_without_role_metadata_fails() -> None:
    hparams = {
        "vision_config": {
            "model_name": "facebook/dinov3-vitl16-pretrain-sat493m",
            "model_type": "dinov3",
            "input_channels": 3,
        },
        "embed_dim": 1024,
        "query_encoder": "separate",
    }
    with pytest.raises(ValueError, match="adapter_names"):
        CheckpointSpec.from_hparams(hparams)

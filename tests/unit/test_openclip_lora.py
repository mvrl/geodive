"""Test exact OpenCLIP attention splitting and LoRA export."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from geodive.adapter import text_train
from geodive.adapter.openclip_lora import (
    TARGETS,
    LoRALinear,
    SplitAttention,
    apply_lora,
    merge_lora,
    repack_attention,
    split_attention,
)


class TinyMlp(nn.Module):
    """Provide OpenCLIP-style MLP projection names."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(width, 2 * width)
        self.c_proj = nn.Linear(2 * width, width)


class TinyBlock(nn.Module):
    """Provide one OpenCLIP-like transformer block."""

    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(width, 2, dropout=0.0)
        self.mlp = TinyMlp(width)


class TinyOpenClip(nn.Module):
    """Provide both OpenCLIP tower paths consumed by text training."""

    def __init__(self) -> None:
        super().__init__()
        self.visual = nn.Module()
        self.visual.transformer = nn.Module()
        self.visual.transformer.resblocks = nn.ModuleList([TinyBlock()])
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList([TinyBlock()])
        self.logit_scale = nn.Parameter(torch.tensor(1.0))


def _attention(block: TinyBlock, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return block.attn(inputs, inputs, inputs, need_weights=False, attn_mask=mask)[0]


def test_split_merge_and_repack_are_exact_for_a_tiny_attention_block() -> None:
    torch.manual_seed(4)
    block = TinyBlock().eval()
    inputs = torch.randn(5, 3, 8)
    mask = torch.full((5, 5), float("-inf")).triu(1)
    original = _attention(block, inputs, mask)
    assert split_attention([block]) == 1
    assert isinstance(block.attn, SplitAttention)
    torch.testing.assert_close(_attention(block, inputs, mask), original, rtol=1e-5, atol=1e-6)
    assert apply_lora([block], rank=2, alpha=4.0) == 6
    for module in block.modules():
        if isinstance(module, LoRALinear):
            assert set(module.state_dict()) == {
                "lora_a",
                "lora_b",
                "base.weight",
                "base.bias",
            }
            with torch.no_grad():
                module.lora_b.normal_(std=0.01)
    adapted = _attention(block, inputs, mask)
    assert merge_lora([block]) == 6
    torch.testing.assert_close(_attention(block, inputs, mask), adapted, rtol=1e-5, atol=1e-6)
    assert repack_attention([block]) == 1
    assert isinstance(block.attn, nn.MultiheadAttention)
    torch.testing.assert_close(_attention(block, inputs, mask), adapted, rtol=1e-5, atol=1e-6)


def test_split_repack_round_trip_preserves_packed_parameters_bitwise() -> None:
    torch.manual_seed(7)
    block = TinyBlock().eval()
    expected = {name: value.clone() for name, value in block.attn.state_dict().items()}
    split_attention([block])
    repack_attention([block])
    assert set(block.attn.state_dict()) == set(expected)
    for name, value in block.attn.state_dict().items():
        assert torch.equal(value, expected[name])


def test_tower_helpers_reject_partial_projection_coverage() -> None:
    invalid_attention = TinyBlock()
    invalid_attention.attn = nn.Identity()
    with pytest.raises(ValueError, match=r"tower\[0\]\.attn: expected nn.MultiheadAttention"):
        split_attention([invalid_attention])

    missing_projection = TinyBlock()
    split_attention([missing_projection])
    del missing_projection.mlp.c_proj
    with pytest.raises(ValueError, match="lora targets: expected 6 .* got 5"):
        apply_lora([missing_projection], rank=2, alpha=4.0)

    missing_parent = TinyBlock()
    split_attention([missing_parent])
    del missing_parent.mlp
    with pytest.raises(ValueError, match=r"tower\[0\]\.mlp: expected"):
        apply_lora([missing_parent], rank=2, alpha=4.0)


def test_merge_and_repack_reject_partial_tower_coverage() -> None:
    block = TinyBlock()
    split_attention([block])
    apply_lora([block], rank=2, alpha=4.0)
    block.mlp.c_proj = block.mlp.c_proj.base
    with pytest.raises(ValueError, match="lora targets: expected 6 .* got 5"):
        merge_lora([block])
    with pytest.raises(ValueError, match="expected SplitAttention"):
        repack_attention([TinyBlock()])


def test_text_training_binds_split_and_adapter_counts(monkeypatch) -> None:
    encoder = SimpleNamespace(model=TinyOpenClip())
    config = SimpleNamespace(lora=SimpleNamespace(rank=2, alpha=4.0, targets=TARGETS))
    monkeypatch.setattr(text_train, "split_attention", lambda _tower: 0)
    with pytest.raises(ValueError, match="split attention coverage: expected 1, got 0"):
        text_train._adapt_model(encoder, config)


def test_text_snapshot_binds_merge_counts(monkeypatch) -> None:
    model = TinyOpenClip()
    for tower in (model.visual.transformer.resblocks, model.transformer.resblocks):
        split_attention(tower)
        apply_lora(tower, rank=2, alpha=4.0)
    monkeypatch.setattr(text_train, "merge_lora", lambda _tower: 0)
    with pytest.raises(ValueError, match="merged LoRA coverage: expected 6, got 0"):
        text_train._merged_snapshot(model)


@pytest.mark.parametrize("targets", [TARGETS, ("q_proj",)])
def test_text_snapshot_preserves_configured_target_subsets(targets) -> None:
    torch.manual_seed(9)
    model = TinyOpenClip().eval()
    text_train._adapt_model(
        SimpleNamespace(model=model),
        SimpleNamespace(lora=SimpleNamespace(rank=2, alpha=4.0, targets=targets)),
    )
    for module in model.modules():
        if isinstance(module, LoRALinear):
            with torch.no_grad():
                module.lora_b.normal_(std=0.01)
    inputs = torch.randn(5, 3, 8)
    mask = torch.full((5, 5), float("-inf")).triu(1)
    towers = (model.visual.transformer.resblocks, model.transformer.resblocks)
    expected = [_attention(tower[0], inputs, mask) for tower in towers]
    state = text_train._merged_snapshot(model, targets)
    restored = TinyOpenClip().eval()
    restored.load_state_dict(state, strict=True)
    for tower, output in zip(
        (restored.visual.transformer.resblocks, restored.transformer.resblocks), expected, strict=True
    ):
        torch.testing.assert_close(_attention(tower[0], inputs, mask), output, rtol=1e-5, atol=1e-6)
    assert all(isinstance(tower[0].attn, SplitAttention) for tower in towers)

"""Test exact OpenCLIP attention splitting and LoRA export."""

from __future__ import annotations

import torch
import torch.nn as nn

from geodive.adapter.openclip_lora import (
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
                "lora_a", "lora_b", "base.weight", "base.bias",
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

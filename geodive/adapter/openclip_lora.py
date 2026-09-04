"""Adapt packed OpenCLIP attention and MLP projections with LoRA."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "c_fc", "c_proj")


class SplitAttention(nn.Module):
    """Expose a packed self-attention layer as four linear projections."""

    def __init__(self, attention: nn.MultiheadAttention) -> None:
        super().__init__()
        _validate_attention(attention)
        dim = attention.embed_dim
        bias = attention.in_proj_bias is not None
        factory = {"device": attention.in_proj_weight.device, "dtype": attention.in_proj_weight.dtype}
        self.num_heads = attention.num_heads
        self.head_dim = dim // attention.num_heads
        self.batch_first = attention.batch_first
        self.dropout = float(attention.dropout)
        self.q_proj = nn.Linear(dim, dim, bias=bias, **factory)
        self.k_proj = nn.Linear(dim, dim, bias=bias, **factory)
        self.v_proj = nn.Linear(dim, dim, bias=bias, **factory)
        self.out_proj = nn.Linear(dim, dim, bias=attention.out_proj.bias is not None, **factory)
        self._copy_from_packed(attention)

    def _copy_from_packed(self, attention: nn.MultiheadAttention) -> None:
        dim = attention.embed_dim
        with torch.no_grad():
            self.q_proj.weight.copy_(attention.in_proj_weight[:dim])
            self.k_proj.weight.copy_(attention.in_proj_weight[dim : 2 * dim])
            self.v_proj.weight.copy_(attention.in_proj_weight[2 * dim :])
            if attention.in_proj_bias is not None:
                self.q_proj.bias.copy_(attention.in_proj_bias[:dim])
                self.k_proj.bias.copy_(attention.in_proj_bias[dim : 2 * dim])
                self.v_proj.bias.copy_(attention.in_proj_bias[2 * dim :])
            self.out_proj.weight.copy_(attention.out_proj.weight)
            if attention.out_proj.bias is not None:
                self.out_proj.bias.copy_(attention.out_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        *,
        need_weights: bool = False,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        **_: object,
    ) -> tuple[torch.Tensor, None]:
        """Apply explicit scaled dot-product attention for OpenCLIP blocks."""
        if need_weights or key_padding_mask is not None:
            raise ValueError("attention: expected weights disabled and no padding mask, got unsupported request")
        key = query if key is None else key
        value = query if value is None else value
        if not self.batch_first:
            query, key, value = (tensor.transpose(0, 1) for tensor in (query, key, value))
        batch, query_len, dim = query.shape
        key_len = key.shape[1]

        def reshape(tensor, length):
            return tensor.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

        q = reshape(self.q_proj(query), query_len)
        k = reshape(self.k_proj(key), key_len)
        v = reshape(self.v_proj(value), key_len)
        mask = _attention_mask(attn_mask, q.dtype)
        dropout = self.dropout if self.training else 0.0
        output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout, is_causal=is_causal)
        output = output.transpose(1, 2).contiguous().view(batch, query_len, dim)
        output = self.out_proj(output)
        return (output if self.batch_first else output.transpose(0, 1)), None


class LoRALinear(nn.Module):
    """Preserve the OpenCLIP training state layout while adding one low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank: expected positive integer, got {rank}")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        self.lora_a = nn.Parameter(base.weight.new_zeros((rank, base.in_features)))
        self.lora_b = nn.Parameter(base.weight.new_zeros((base.out_features, rank)))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        update = F.linear(F.linear(inputs, self.lora_a), self.lora_b)
        return self.base(inputs) + update * (self.alpha / self.rank)

    def merged_weight(self) -> torch.Tensor:
        """Return the frozen weight plus its low-rank update."""
        return self.base.weight.detach() + (self.alpha / self.rank) * (self.lora_b.detach() @ self.lora_a.detach())


def _validate_attention(attention: nn.MultiheadAttention) -> None:
    supported = attention.kdim == attention.embed_dim and attention.vdim == attention.embed_dim
    supported &= attention.bias_k is None and attention.bias_v is None and not attention.add_zero_attn
    if not supported:
        raise ValueError("attention: expected standard equal-width self-attention, got unsupported layout")


def _attention_mask(mask: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    if mask is None or mask.dtype != torch.bool:
        return mask
    return torch.zeros_like(mask, dtype=dtype).masked_fill(mask, float("-inf"))


def _blocks(tower: Iterable[nn.Module]) -> tuple[nn.Module, ...]:
    return tuple(tower)


def split_attention(tower: Iterable[nn.Module]) -> int:
    """Replace each packed block attention layer with explicit projections."""
    blocks = _blocks(tower)
    count = 0
    for index, block in enumerate(blocks):
        attention = getattr(block, "attn", None)
        if not isinstance(attention, nn.MultiheadAttention):
            raise ValueError(f"tower[{index}].attn: expected nn.MultiheadAttention, got {type(attention).__name__}")
        block.attn = SplitAttention(attention)
        count += 1
    return count


def apply_lora(
    tower: Iterable[nn.Module],
    rank: int,
    alpha: float,
    targets: Sequence[str] = TARGETS,
) -> int:
    """Wrap every targeted attention and MLP projection."""
    blocks = _blocks(tower)
    count = 0
    for index, block in enumerate(blocks):
        for name in ("attn", "mlp"):
            parent = getattr(block, name, None)
            if parent is None:
                raise ValueError(f"tower[{index}].{name}: expected attn and mlp submodules, got missing")
            for child_name, child in tuple(parent.named_children()):
                if child_name in targets and isinstance(child, nn.Linear):
                    setattr(parent, child_name, LoRALinear(child, rank, alpha))
                    count += 1
    expected = len(blocks) * len(targets)
    if count != expected:
        raise ValueError(f"lora targets: expected {expected} wrapped projections, got {count}")
    for block in blocks:
        block._lora_target_count = len(targets)
    return count


def merge_lora(tower: Iterable[nn.Module]) -> int:
    """Merge every low-rank update into its frozen linear layer."""
    blocks = _blocks(tower)
    expected_per_block = 0
    if blocks:
        expected_per_block = sum(
            isinstance(child, LoRALinear)
            for parent in (getattr(blocks[0], "attn", None), getattr(blocks[0], "mlp", None))
            if parent is not None
            for child in parent.children()
        )
        expected_per_block = int(getattr(blocks[0], "_lora_target_count", expected_per_block))
    expected = len(blocks) * expected_per_block
    count = 0
    for block in blocks:
        for parent in (getattr(block, "attn", None), getattr(block, "mlp", None)):
            if parent is None:
                continue
            for name, child in tuple(parent.named_children()):
                if isinstance(child, LoRALinear):
                    with torch.no_grad():
                        child.base.weight.copy_(child.merged_weight())
                    setattr(parent, name, child.base)
                    count += 1
    if count != expected:
        raise ValueError(f"lora targets: expected {expected} wrapped projections, got {count}")
    return count


def _packed_attention(split: SplitAttention) -> nn.MultiheadAttention:
    dim = split.q_proj.out_features
    bias = split.q_proj.bias is not None
    packed = nn.MultiheadAttention(
        dim,
        split.num_heads,
        dropout=split.dropout,
        bias=bias,
        batch_first=split.batch_first,
        device=split.q_proj.weight.device,
        dtype=split.q_proj.weight.dtype,
    )
    with torch.no_grad():
        packed.in_proj_weight.copy_(
            torch.cat(
                [
                    split.q_proj.weight,
                    split.k_proj.weight,
                    split.v_proj.weight,
                ]
            )
        )
        if bias:
            packed.in_proj_bias.copy_(
                torch.cat(
                    [
                        split.q_proj.bias,
                        split.k_proj.bias,
                        split.v_proj.bias,
                    ]
                )
            )
        packed.out_proj.weight.copy_(split.out_proj.weight)
        if packed.out_proj.bias is not None and split.out_proj.bias is not None:
            packed.out_proj.bias.copy_(split.out_proj.bias)
    return packed


def repack_attention(tower: Iterable[nn.Module]) -> int:
    """Restore split attention layers to OpenCLIP's packed state layout."""
    blocks = _blocks(tower)
    count = 0
    for index, block in enumerate(blocks):
        split = getattr(block, "attn", None)
        if not isinstance(split, SplitAttention):
            raise ValueError(f"tower[{index}].attn: expected SplitAttention, got {type(split).__name__}")
        block.attn = _packed_attention(split)
        count += 1
    return count


__all__ = [
    "LoRALinear",
    "SplitAttention",
    "TARGETS",
    "apply_lora",
    "merge_lora",
    "repack_attention",
    "split_attention",
]

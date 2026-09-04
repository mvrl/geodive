"""Provide the retrieval objective for image-adapter training."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def duplicate_anchor_mask(
    logits: torch.Tensor,
    owner: torch.Tensor,
    anchor_keys: Sequence[str],
) -> torch.Tensor:
    """Mask non-owner columns that contain the same anchor tile."""
    if logits.shape[1] != len(anchor_keys):
        raise ValueError(f"anchor_keys: expected {logits.shape[1]} values, got {len(anchor_keys)}")
    first: dict[str, int] = {}
    ids = []
    for position, key in enumerate(anchor_keys):
        value = str(key)
        ids.append(-(position + 1) if not value else first.setdefault(value, position))
    key_ids = torch.as_tensor(ids, device=logits.device)
    same = key_ids.unsqueeze(0) == key_ids[owner].unsqueeze(1)
    own = torch.arange(logits.shape[1], device=logits.device).unsqueeze(0) == owner.unsqueeze(1)
    return logits.masked_fill(same & ~own, torch.finfo(logits.dtype).min)


def one_way_infonce(
    query: torch.Tensor,
    tile: torch.Tensor,
    owner: torch.Tensor,
    anchor_keys: Sequence[str],
    *,
    temperature: float = 0.03,
    mask_duplicates: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute crop-to-tile cross entropy with optional duplicate masking."""
    if query.ndim != 2 or tile.ndim != 2 or query.shape[1] != tile.shape[1]:
        raise ValueError(f"embeddings: expected aligned [Q,D] and [B,D], got {query.shape} and {tile.shape}")
    if owner.shape != (len(query),) or torch.any((owner < 0) | (owner >= len(tile))):
        raise ValueError(f"owner: expected {len(query)} indices in [0, {len(tile)}), got invalid")
    if temperature <= 0:
        raise ValueError(f"temperature: expected positive value, got {temperature}")
    logits = torch.matmul(query, tile.t()) / temperature
    if mask_duplicates:
        logits = duplicate_anchor_mask(logits, owner, anchor_keys)
    loss = F.cross_entropy(logits, owner)
    with torch.no_grad():
        accuracy = (logits.argmax(1) == owner).float().mean()
        positive = (query * tile[owner]).sum(1).mean()
    return {"loss": loss, "accuracy": accuracy, "positive_cosine": positive, "logits": logits}


__all__ = ["duplicate_anchor_mask", "one_way_infonce"]

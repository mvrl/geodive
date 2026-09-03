"""Provide retrieval and bound objectives for image-adapter training."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def duplicate_anchor_mask(
    logits: torch.Tensor, owner: torch.Tensor, anchor_keys: Sequence[str],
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
    query: torch.Tensor, tile: torch.Tensor, owner: torch.Tensor,
    anchor_keys: Sequence[str], *, temperature: float = 0.03,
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


def exact_descendant_s_star(
    query: torch.Tensor, descendants: torch.Tensor, owner: torch.Tensor,
) -> torch.Tensor:
    """Return the exact maximum query similarity over supplied descendants."""
    if descendants.ndim != 2 or query.ndim != 2 or descendants.shape[1] != query.shape[1]:
        raise ValueError(f"descendants: expected [M,{query.shape[-1]}], got {descendants.shape}")
    if owner.shape != (len(descendants),) or torch.any((owner < 0) | (owner >= len(query))):
        raise ValueError(f"owner: expected {len(descendants)} indices in [0, {len(query)}), got invalid")
    counts = torch.bincount(owner, minlength=len(query))
    if torch.any(counts == 0):
        raise ValueError(f"owner: expected descendants for every query, got counts {counts.tolist()}")
    similarity = (query[owner] * descendants).sum(1)
    output = torch.full((len(query),), torch.finfo(similarity.dtype).min, device=query.device)
    return output.scatter_reduce(0, owner, similarity, reduce="amax", include_self=True)


def pinball_loss(prediction: torch.Tensor, target: torch.Tensor, quantile: float) -> torch.Tensor:
    """Return asymmetric quantile loss for an upper-bound prediction."""
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile: expected value in (0, 1), got {quantile}")
    residual = target - prediction
    return (quantile * torch.relu(residual) + (1.0 - quantile) * torch.relu(-residual)).mean()


def trapezoid_loss(
    prediction: torch.Tensor, target: torch.Tensor, *, margin: float = 0.05,
    lambda_tight: float = 0.5,
) -> torch.Tensor:
    """Return the retained soft-validity and hinge-tightness objective."""
    validity = F.softplus(target - prediction)
    tightness = torch.relu(prediction - target - margin)
    return (validity + lambda_tight * tightness).mean()


__all__ = [
    "duplicate_anchor_mask", "exact_descendant_s_star", "one_way_infonce",
    "pinball_loss", "trapezoid_loss",
]

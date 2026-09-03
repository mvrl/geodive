"""Validate patch caches and score the three supported MaxSim universes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geodive.cache.schema import BoundCacheInfo, PatchCacheInfo, validate_patch_cache


@dataclass(frozen=True)
class PatchCache:
    """Hold memory-mapped patch tensors and their validated schema."""

    info: PatchCacheInfo
    gallery: np.ndarray
    query: np.ndarray

    @property
    def patch_count(self) -> int:
        """Return the inferred shared patch count."""
        return int(self.info.gallery_shape[1])

    @property
    def dimension(self) -> int:
        """Return the shared patch embedding width."""
        return int(self.info.gallery_shape[2])


def load_patch_cache(stem: str | Path, bound_cache: BoundCacheInfo) -> PatchCache:
    """Load a float16 aligned patch-cache pair with an inferred patch count."""
    info = validate_patch_cache(stem, bound_cache)
    if info.dtype != "float16":
        raise ValueError(f"patch dtype: expected float16, got {info.dtype}")
    gallery = np.load(info.stem.with_suffix(".gallery.npy"), mmap_mode="r", allow_pickle=False)
    query = np.load(info.stem.with_suffix(".query.npy"), mmap_mode="r", allow_pickle=False)
    return PatchCache(info, gallery, query)


def _validate_device(device: str | torch.device) -> torch.device:
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"device: expected available CUDA device, got {selected}")
    if selected.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError(f"device: expected available MPS device, got {selected}")
    return selected


def _validate_batches(query_batch: int, candidate_batch: int) -> None:
    if query_batch <= 0 or candidate_batch <= 0:
        raise ValueError(
            f"batch sizes: expected positive values, got {query_batch} and {candidate_batch}"
        )


def _validate_tokens(query: Any, gallery: Any) -> tuple[int, int]:
    query_shape, gallery_shape = tuple(query.shape), tuple(gallery.shape)
    if len(query_shape) != 3 or len(gallery_shape) != 3:
        raise ValueError(f"patch tensors: expected [N, P, D], got {query_shape} and {gallery_shape}")
    if query_shape[1:] != gallery_shape[1:]:
        raise ValueError(f"patch layout: expected shared [P, D], got {query_shape[1:]} and {gallery_shape[1:]}")
    return int(query_shape[0]), int(gallery_shape[0])


def _targets(values: Any, count: int, gallery_count: int) -> np.ndarray:
    targets = np.asarray(values, dtype=np.int64)
    if targets.shape != (count,):
        raise ValueError(f"targets: expected shape {(count,)}, got {targets.shape}")
    if np.any((targets < 0) | (targets >= gallery_count)):
        raise ValueError(f"targets: expected indices in [0, {gallery_count}), got invalid values")
    return targets


def _to_tensor(values: Any, device: torch.device) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        return values.to(device=device, dtype=torch.float32)
    return torch.tensor(np.asarray(values), device=device, dtype=torch.float32)


def _gather(values: Any, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        selected = torch.as_tensor(indices, device=values.device, dtype=torch.long)
        return values[selected].to(device=device, dtype=torch.float32)
    return _to_tensor(np.asarray(values)[indices], device)


def _maxsim_kernel(query: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    if query.ndim != 3 or candidates.ndim != 4:
        raise ValueError(
            f"kernel inputs: expected [B, P, D] and [B, M, P, D], got {tuple(query.shape)} and {tuple(candidates.shape)}"
        )
    if query.shape[0] != candidates.shape[0] or query.shape[2] != candidates.shape[3]:
        raise ValueError(f"kernel layout: expected aligned batch and width, got {tuple(query.shape)} and {tuple(candidates.shape)}")
    pairwise = torch.einsum("bqd,bmkd->bmqk", query.float(), candidates.float())
    return pairwise.amax(dim=-1).sum(dim=-1)


def _candidate_ranks(
    query: Any,
    gallery: Any,
    candidates: np.ndarray,
    targets: np.ndarray,
    *,
    sentinel: int,
    device: torch.device,
    candidate_batch: int,
) -> np.ndarray:
    query_tensor = _to_tensor(query, device)
    present = candidates == targets[:, None]
    active = present.any(axis=1)
    target_tokens = _gather(gallery, targets[:, None], device)
    target_scores = _maxsim_kernel(query_tensor, target_tokens)[:, 0]
    greater = torch.zeros(len(query_tensor), dtype=torch.int64, device=device)
    with torch.no_grad():
        for start in range(0, candidates.shape[1], candidate_batch):
            chunk = candidates[:, start : start + candidate_batch]
            scores = _maxsim_kernel(query_tensor, _gather(gallery, chunk, device))
            competitors = torch.as_tensor(chunk != targets[:, None], device=device)
            greater += ((scores > target_scores[:, None]) & competitors).sum(
                dim=1, dtype=torch.int64,
            )
    ranks = np.full(len(query_tensor), int(sentinel), dtype=np.int64)
    ranks[active] = greater.cpu().numpy()[active] + 1
    return ranks


def full_gallery_maxsim_ranks(
    query_patches: Any,
    gallery_patches: Any,
    targets: Any,
    *,
    device: str | torch.device = "cpu",
    query_batch: int = 4,
    gallery_batch: int = 256,
) -> np.ndarray:
    """Rank targets by MaxSim over every gallery item."""
    _validate_batches(query_batch, gallery_batch)
    n_queries, n_gallery = _validate_tokens(query_patches, gallery_patches)
    target_array = _targets(targets, n_queries, n_gallery)
    selected = _validate_device(device)
    output = np.empty(n_queries, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, n_queries, query_batch):
            stop = min(start + query_batch, n_queries)
            query = _to_tensor(query_patches[start:stop], selected)
            target = target_array[start:stop]
            target_tokens = _gather(gallery_patches, target[:, None], selected)
            target_scores = _maxsim_kernel(query, target_tokens)[:, 0]
            greater = torch.zeros(stop - start, dtype=torch.int64, device=selected)
            for left in range(0, n_gallery, gallery_batch):
                right = min(left + gallery_batch, n_gallery)
                shared = _to_tensor(gallery_patches[left:right], selected)
                candidates = shared[None, :].expand(stop - start, -1, -1, -1)
                scores = _maxsim_kernel(query, candidates)
                indices = torch.arange(left, right, device=selected)[None, :]
                competitors = indices != torch.as_tensor(target[:, None], device=selected)
                greater += ((scores > target_scores[:, None]) & competitors).sum(
                    dim=1, dtype=torch.int64,
                )
            output[start:stop] = greater.cpu().numpy() + 1
    return output


def cosine_shortlist_maxsim_ranks(
    query_global: Any,
    gallery_global: Any,
    query_patches: Any,
    gallery_patches: Any,
    targets: Any,
    *,
    cosine_scores: Any | None = None,
    shortlist: int = 200,
    device: str | torch.device = "cpu",
    query_batch: int = 4,
    candidate_batch: int = 64,
) -> np.ndarray:
    """Rank targets by MaxSim inside the exhaustive-cosine shortlist."""
    _validate_batches(query_batch, candidate_batch)
    n_queries, n_gallery = _validate_tokens(query_patches, gallery_patches)
    target_array = _targets(targets, n_queries, n_gallery)
    query_values, gallery_values = np.asarray(query_global), np.asarray(gallery_global)
    if query_values.ndim != 2 or gallery_values.ndim != 2:
        raise ValueError(f"global embeddings: expected aligned [Q, D] and [N, D], got {query_values.shape} and {gallery_values.shape}")
    if query_values.shape != (n_queries, gallery_values.shape[1]) or gallery_values.shape[0] != n_gallery:
        raise ValueError(f"global embeddings: expected {n_queries} queries and {n_gallery} gallery items, got {query_values.shape} and {gallery_values.shape}")
    if shortlist <= 0:
        raise ValueError(f"shortlist: expected positive width over {n_gallery} gallery items, got {shortlist}")
    selected, width = _validate_device(device), min(int(shortlist), n_gallery)
    cosine_values = None if cosine_scores is None else np.asarray(cosine_scores, dtype=np.float32)
    if cosine_values is not None and cosine_values.shape != (n_queries, n_gallery):
        raise ValueError(f"cosine_scores: expected shape {(n_queries, n_gallery)}, got {cosine_values.shape}")
    gallery_tensor = None if cosine_values is not None else _to_tensor(gallery_values, selected)
    output = np.empty(n_queries, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, n_queries, query_batch):
            stop = min(start + query_batch, n_queries)
            cosine = (_to_tensor(cosine_values[start:stop], selected) if cosine_values is not None
                      else _to_tensor(query_values[start:stop], selected) @ gallery_tensor.T)
            candidates = torch.topk(cosine, width, dim=1).indices.cpu().numpy()
            output[start:stop] = _candidate_ranks(
                query_patches[start:stop], gallery_patches, candidates, target_array[start:stop],
                sentinel=width + 1, device=selected, candidate_batch=candidate_batch,
            )
    return output


def visited_set_maxsim_rank(
    query_patches: Any,
    gallery_patches: Any,
    cosine: Any,
    target: int,
    visited: Any,
    *,
    shortlist: int = 200,
    device: str | torch.device = "cpu",
    candidate_batch: int = 64,
) -> int:
    """Rank one target by MaxSim over the cosine top-k of its visited set."""
    selected = _validate_device(device)
    nodes = np.asarray(visited, dtype=np.int64)
    scores = np.asarray(cosine, dtype=np.float32)
    query_shape, gallery_shape = tuple(query_patches.shape), tuple(gallery_patches.shape)
    if len(query_shape) != 2 or len(gallery_shape) != 3 or query_shape != gallery_shape[1:]:
        raise ValueError(f"patch layout: expected [P, D] and [N, P, D], got {query_shape} and {gallery_shape}")
    if nodes.ndim != 1 or len(nodes) == 0 or len(np.unique(nodes)) != len(nodes):
        raise ValueError(f"visited: expected non-empty unique indices, got shape {nodes.shape}")
    if scores.shape != (gallery_shape[0],) or np.any((nodes < 0) | (nodes >= len(scores))):
        raise ValueError(f"visited: expected indices in [0, {len(scores)}), got invalid values")
    if not 0 <= int(target) < len(scores) or shortlist <= 0 or candidate_batch <= 0:
        raise ValueError(f"target and shortlist: expected valid target and positive widths, got {target} and {shortlist}")
    if not np.any(nodes == int(target)):
        return len(nodes) + 1
    width = min(int(shortlist), len(nodes))
    local = torch.topk(_to_tensor(scores[nodes], selected), width).indices.cpu().numpy()
    candidates = nodes[local][None, :]
    rank = _candidate_ranks(
        np.asarray(query_patches)[None, ...], gallery_patches, candidates,
        np.asarray([target], dtype=np.int64), sentinel=len(nodes) + 1,
        device=selected, candidate_batch=candidate_batch,
    )
    return int(rank[0])


__all__ = [
    "PatchCache",
    "cosine_shortlist_maxsim_ranks",
    "full_gallery_maxsim_ranks",
    "load_patch_cache",
    "visited_set_maxsim_rank",
]

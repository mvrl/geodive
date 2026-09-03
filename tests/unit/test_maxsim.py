"""Test each MaxSim candidate universe and patch-cache validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import geodive.maxsim as maxsim
from geodive.cache.schema import BoundCacheInfo
from geodive.maxsim import (
    cosine_shortlist_maxsim_ranks,
    full_gallery_maxsim_ranks,
    load_patch_cache,
    visited_set_maxsim_rank,
)


def _tokens() -> tuple[np.ndarray, np.ndarray]:
    query = np.asarray([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    gallery = np.asarray(
        [
            [[0.8, 0.0], [0.0, 0.8]],
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 1.0]],
            [[0.9, 0.9], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    return query, gallery


def _scores(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    pairwise = np.sum(query[:, None, None, :] * gallery[None, :, :, :], axis=-1)
    return pairwise.max(axis=2).sum(axis=0)


def _strict_rank(scores: np.ndarray, candidates: np.ndarray, target: int, sentinel: int) -> int:
    if target not in candidates:
        return sentinel
    return int(np.sum(scores[candidates] > scores[target])) + 1


def test_three_universes_have_distinct_hand_computed_semantics() -> None:
    query_patches, gallery_patches = _tokens()
    query_global = np.asarray([[1.0, 0.0]], dtype=np.float32)
    gallery_global = np.asarray([[0.7, 0.0], [1.0, 0.0], [0.9, 0.0], [0.6, 0.0]])
    full = full_gallery_maxsim_ranks(query_patches, gallery_patches, [0])
    top_two = cosine_shortlist_maxsim_ranks(
        query_global, gallery_global, query_patches, gallery_patches, [0], shortlist=2,
    )
    visited = visited_set_maxsim_rank(
        query_patches[0], gallery_patches, gallery_global[:, 0], 0, [0, 1, 3], shortlist=2,
    )
    missing = visited_set_maxsim_rank(
        query_patches[0], gallery_patches, gallery_global[:, 0], 0, [0, 1, 3], shortlist=1,
    )
    assert full.tolist() == [2]
    assert top_two.tolist() == [3]
    assert visited == 1
    assert missing == 4


def test_maxsim_matches_numpy_brute_force_for_every_universe() -> None:
    rng = np.random.default_rng(8)
    query_patches = rng.normal(size=(3, 3, 4)).astype(np.float32)
    gallery_patches = rng.normal(size=(7, 3, 4)).astype(np.float32)
    query_global = rng.normal(size=(3, 4)).astype(np.float32)
    gallery_global = rng.normal(size=(7, 4)).astype(np.float32)
    targets = np.asarray([0, 3, 6])
    maxsim = np.stack([_scores(query, gallery_patches) for query in query_patches])
    expected_full = np.asarray([
        _strict_rank(maxsim[row], np.arange(7), int(target), 8)
        for row, target in enumerate(targets)
    ])
    cosine = query_global @ gallery_global.T
    candidates = np.argsort(-cosine, axis=1)[:, :4]
    expected_short = np.asarray([
        _strict_rank(maxsim[row], candidates[row], int(target), 5)
        for row, target in enumerate(targets)
    ])
    actual_full = full_gallery_maxsim_ranks(
        query_patches, gallery_patches, targets, query_batch=2, gallery_batch=3,
    )
    actual_short = cosine_shortlist_maxsim_ranks(
        query_global, gallery_global, query_patches, gallery_patches, targets,
        cosine_scores=cosine, shortlist=4, query_batch=2, candidate_batch=2,
    )
    np.testing.assert_array_equal(actual_full, expected_full)
    np.testing.assert_array_equal(actual_short, expected_short)
    nodes = np.asarray([0, 2, 3, 5, 6])
    local = nodes[np.argsort(-cosine[1, nodes])[:3]]
    expected_visit = _strict_rank(maxsim[1], local, int(targets[1]), len(nodes) + 1)
    assert visited_set_maxsim_rank(
        query_patches[1], gallery_patches, cosine[1], int(targets[1]), nodes,
        shortlist=3, candidate_batch=2,
    ) == expected_visit


def _shape_sensitive_tokens() -> tuple[np.ndarray, np.ndarray]:
    generator = torch.Generator().manual_seed(8)
    query = torch.randn(1, 7, 31, generator=generator)
    gallery = torch.randn(8, 7, 31, generator=generator)
    gallery[1:] *= 0.01
    return query.numpy(), gallery.numpy()


def test_shape_sensitive_target_self_score_golden() -> None:
    query_patches, gallery_patches = _shape_sensitive_tokens()
    query_global = np.asarray([[1.0, 0.0]], dtype=np.float32)
    gallery_global = np.asarray([[1.0, 0.0]] + [[0.0, 0.0]] * 7, dtype=np.float32)
    full = full_gallery_maxsim_ranks(
        query_patches, gallery_patches, [0], gallery_batch=8,
    )
    shortlist = cosine_shortlist_maxsim_ranks(
        query_global, gallery_global, query_patches, gallery_patches, [0], shortlist=8,
    )
    visited = visited_set_maxsim_rank(
        query_patches[0], gallery_patches, gallery_global[:, 0], 0, np.arange(8),
        shortlist=8, candidate_batch=8,
    )
    assert full.tolist() == [1]
    assert shortlist.tolist() == [1]
    assert visited == 1


def test_target_index_is_not_counted_as_a_competitor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = maxsim._maxsim_kernel

    def shape_shift(query: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        scores = original(query, candidates)
        if candidates.shape[1] > 1:
            scores[:, 0] += 1.0
        return scores

    monkeypatch.setattr(maxsim, "_maxsim_kernel", shape_shift)
    query_patches = np.ones((1, 1, 2), dtype=np.float32)
    gallery_patches = np.zeros((4, 1, 2), dtype=np.float32)
    gallery_patches[0] = 1.0
    query_global = np.asarray([[1.0, 0.0]], dtype=np.float32)
    gallery_global = np.asarray([[1.0, 0.0]] + [[0.0, 0.0]] * 3, dtype=np.float32)
    assert full_gallery_maxsim_ranks(
        query_patches, gallery_patches, [0], gallery_batch=4,
    ).tolist() == [1]
    assert cosine_shortlist_maxsim_ranks(
        query_global, gallery_global, query_patches, gallery_patches, [0], shortlist=4,
    ).tolist() == [1]
    assert visited_set_maxsim_rank(
        query_patches[0], gallery_patches, gallery_global[:, 0], 0, np.arange(4),
        shortlist=4, candidate_batch=4,
    ) == 1


def _bound_info(stem: Path) -> BoundCacheInfo:
    shapes = {"node_emb": (4, 2), "query_emb": (1, 2)}
    return BoundCacheInfo(stem, "bound", "image", shapes, {}, {})


def test_patch_cache_infers_patch_count_and_requires_float16(tmp_path: Path) -> None:
    stem = tmp_path / "patches"
    np.save(stem.with_suffix(".gallery.npy"), np.zeros((4, 5, 2), dtype=np.float16))
    np.save(stem.with_suffix(".query.npy"), np.zeros((1, 5, 2), dtype=np.float16))
    stem.with_suffix(".patch.json").write_text(json.dumps({
        "modality": "image_patches", "bound_identity": "bound",
    }))
    cache = load_patch_cache(stem, _bound_info(stem))
    assert cache.patch_count == 5
    assert cache.dimension == 2
    np.save(stem.with_suffix(".gallery.npy"), np.zeros((4, 5, 2), dtype=np.float32))
    np.save(stem.with_suffix(".query.npy"), np.zeros((1, 5, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="patch dtype: expected float16, got float32"):
        load_patch_cache(stem, _bound_info(stem))


def test_patch_cache_requires_identity_sidecar(tmp_path: Path) -> None:
    stem = tmp_path / "patches"
    np.save(stem.with_suffix(".gallery.npy"), np.zeros((4, 5, 2), dtype=np.float16))
    np.save(stem.with_suffix(".query.npy"), np.zeros((1, 5, 2), dtype=np.float16))
    with pytest.raises(ValueError, match="patch metadata: expected sidecar"):
        load_patch_cache(stem, _bound_info(stem))

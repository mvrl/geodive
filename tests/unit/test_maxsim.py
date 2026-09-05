"""Test each MaxSim candidate universe and patch-cache validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import geodive.rerank.maxsim as maxsim
from geodive.cache.schema import BoundCacheInfo, PatchCacheInfo
from geodive.rerank.maxsim import (
    PatchCache,
    cosine_shortlist_maxsim_ranks,
    full_gallery_maxsim_ranks,
    load_patch_cache,
    prepare_patch_cache,
    visited_set_maxsim_ranks,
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


def test_maxsim_sums_maximum_cosines_of_unit_patch_tokens() -> None:
    query = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    candidates = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]], [[0.6, 0.8], [0.6, 0.8]]]])
    torch.testing.assert_close(maxsim._maxsim_kernel(query, candidates), torch.tensor([[2.0, 1.4]]))


def _strict_rank(scores: np.ndarray, candidates: np.ndarray, target: int, sentinel: int) -> int:
    if target not in candidates:
        return sentinel
    return int(np.sum(scores[candidates] > scores[target])) + 1


def _row_visited_result(
    query_patches: np.ndarray,
    gallery_patches: np.ndarray,
    cosine: np.ndarray,
    target: int,
    visited: np.ndarray,
    shortlist: int,
    candidate_batch: int = 64,
) -> tuple[int, np.float32]:
    nodes = np.asarray(visited, dtype=np.int64)
    if target not in nodes:
        return len(nodes) + 1, np.float32(np.nan)
    width = min(shortlist, len(nodes))
    local = torch.topk(torch.as_tensor(cosine[nodes]), width).indices.numpy()
    result = maxsim._candidate_result(
        query_patches[None],
        gallery_patches,
        nodes[local][None],
        np.asarray([target]),
        sentinel=len(nodes) + 1,
        device=torch.device("cpu"),
        candidate_batch=candidate_batch,
    )
    return int(result.ranks[0]), result.target_scores[0]


def test_three_universes_have_distinct_hand_computed_semantics() -> None:
    query_patches, gallery_patches = _tokens()
    query_global = np.asarray([[1.0, 0.0]], dtype=np.float32)
    gallery_global = np.asarray([[0.7, 0.0], [1.0, 0.0], [0.9, 0.0], [0.6, 0.0]])
    full = full_gallery_maxsim_ranks(query_patches, gallery_patches, [0])
    top_two = cosine_shortlist_maxsim_ranks(
        query_global,
        gallery_global,
        query_patches,
        gallery_patches,
        [0],
        shortlist=2,
    )
    visited = _row_visited_result(
        query_patches[0],
        gallery_patches,
        gallery_global[:, 0],
        0,
        np.asarray([0, 1, 3]),
        shortlist=2,
    )[0]
    missing = _row_visited_result(
        query_patches[0],
        gallery_patches,
        gallery_global[:, 0],
        0,
        np.asarray([0, 1, 3]),
        shortlist=1,
    )[0]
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
    expected_full = np.asarray(
        [_strict_rank(maxsim[row], np.arange(7), int(target), 8) for row, target in enumerate(targets)]
    )
    cosine = query_global @ gallery_global.T
    candidates = np.argsort(-cosine, axis=1)[:, :4]
    expected_short = np.asarray(
        [_strict_rank(maxsim[row], candidates[row], int(target), 5) for row, target in enumerate(targets)]
    )
    actual_full = full_gallery_maxsim_ranks(
        query_patches,
        gallery_patches,
        targets,
        query_batch=2,
        gallery_batch=3,
    )
    actual_short = cosine_shortlist_maxsim_ranks(
        query_global,
        gallery_global,
        query_patches,
        gallery_patches,
        targets,
        cosine_scores=cosine,
        shortlist=4,
        query_batch=2,
        candidate_batch=2,
    )
    np.testing.assert_array_equal(actual_full, expected_full)
    np.testing.assert_array_equal(actual_short, expected_short)
    nodes = np.asarray([0, 2, 3, 5, 6])
    local = nodes[np.argsort(-cosine[1, nodes])[:3]]
    expected_visit = _strict_rank(maxsim[1], local, int(targets[1]), len(nodes) + 1)
    assert (
        _row_visited_result(
            query_patches[1],
            gallery_patches,
            cosine[1],
            int(targets[1]),
            nodes,
            shortlist=3,
            candidate_batch=2,
        )[0]
        == expected_visit
    )


def test_streaming_and_device_resident_scores_are_bit_identical() -> None:
    rng = np.random.default_rng(31)
    query = rng.normal(size=(5, 7, 11)).astype(np.float16)
    gallery = rng.normal(size=(13, 7, 11)).astype(np.float16)
    targets = np.asarray([0, 3, 6, 9, 12], dtype=np.int64)
    candidates = np.tile(np.arange(len(gallery)), (len(query), 1))
    selected = torch.device("cpu")
    info = PatchCacheInfo(
        Path("synthetic"),
        gallery.shape,
        query.shape,
        "float16",
        "image_patches",
        "bound",
        {},
    )
    resident = prepare_patch_cache(PatchCache(info, gallery, query), selected, "device")
    streaming_scores = maxsim._maxsim_kernel(
        maxsim._to_tensor(query, selected),
        maxsim._gather(gallery, candidates, selected),
    ).numpy()
    resident_scores = maxsim._maxsim_kernel(
        maxsim._to_tensor(query, selected),
        maxsim._gather(resident.gallery, candidates, selected),
    ).numpy()
    assert resident.gallery.dtype == torch.float16
    assert resident.gallery_residency == "device"
    assert np.array_equal(
        streaming_scores.view(np.uint32),
        resident_scores.view(np.uint32),
    )
    streaming_ranks = full_gallery_maxsim_ranks(
        query,
        gallery,
        targets,
        query_batch=2,
        gallery_batch=5,
    )
    resident_ranks = full_gallery_maxsim_ranks(
        query,
        resident.gallery,
        targets,
        query_batch=2,
        gallery_batch=5,
    )
    assert np.array_equal(streaming_ranks, resident_ranks)


def test_device_residency_fails_loudly_when_cuda_gallery_does_not_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gallery = np.zeros((4, 5, 2), dtype=np.float16)
    query = np.zeros((1, 5, 2), dtype=np.float16)
    info = PatchCacheInfo(
        Path("synthetic"),
        gallery.shape,
        query.shape,
        "float16",
        "image_patches",
        "bound",
        {},
    )
    required = gallery.nbytes
    monkeypatch.setattr(maxsim, "_validate_device", lambda _: torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (required - 1, required * 2))
    with pytest.raises(
        RuntimeError,
        match=rf"gallery residency bytes: expected at most {required - 1} free on cuda, got {required}",
    ):
        prepare_patch_cache(PatchCache(info, gallery, query), "cuda", "device")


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
        query_patches,
        gallery_patches,
        [0],
        gallery_batch=8,
    )
    shortlist = cosine_shortlist_maxsim_ranks(
        query_global,
        gallery_global,
        query_patches,
        gallery_patches,
        [0],
        shortlist=8,
    )
    visited = _row_visited_result(
        query_patches[0],
        gallery_patches,
        gallery_global[:, 0],
        0,
        np.arange(8),
        shortlist=8,
        candidate_batch=8,
    )[0]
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
        query_patches,
        gallery_patches,
        [0],
        gallery_batch=4,
    ).tolist() == [1]
    assert cosine_shortlist_maxsim_ranks(
        query_global,
        gallery_global,
        query_patches,
        gallery_patches,
        [0],
        shortlist=4,
    ).tolist() == [1]
    assert (
        _row_visited_result(
            query_patches[0],
            gallery_patches,
            gallery_global[:, 0],
            0,
            np.arange(4),
            shortlist=4,
            candidate_batch=4,
        )[0]
        == 1
    )
    visits = (np.arange(4), np.arange(3, -1, -1))
    assert visited_set_maxsim_ranks(
        query_patches,
        gallery_patches,
        gallery_global[:, 0][None, :],
        [0],
        [0, 0],
        visits.__getitem__,
        [4, 4],
        shortlist=4,
        visited_batch=2,
        candidate_batch=4,
    ).tolist() == [1, 1]


def test_batched_visited_sets_match_row_scoring_bit_for_bit() -> None:
    rng = np.random.default_rng(19)
    query_patches = rng.normal(size=(6, 3, 4)).astype(np.float32)
    gallery_patches = rng.normal(size=(8, 3, 4)).astype(np.float32)
    gallery_patches[1] = gallery_patches[0]
    cosine = rng.normal(size=(6, 8)).astype(np.float32)
    cosine[0, :3] = [3.0, 2.0, 1.0]
    targets = np.asarray([0, 3, 6, 4, 5, 7], dtype=np.int64)
    queries = np.arange(6, dtype=np.int64)
    visits = (
        np.asarray([0, 1, 2, 3, 4, 5]),
        np.asarray([3, 2, 1]),
        np.asarray([0, 1, 2, 3, 4]),
        np.asarray([4, 2]),
        np.asarray([5, 4, 3, 2]),
        np.asarray([7, 6, 5, 4, 3, 2]),
    )
    widths = np.asarray([len(row) for row in visits], dtype=np.int64)
    row_results = [
        _row_visited_result(
            query_patches[query],
            gallery_patches,
            cosine[query],
            int(targets[query]),
            visits[query],
            shortlist=3,
            candidate_batch=2,
        )
        for query in queries
    ]
    expected_ranks = np.asarray([result[0] for result in row_results])
    expected_scores = np.asarray([result[1] for result in row_results])
    batched = maxsim._batched_visited_result(
        query_patches,
        gallery_patches,
        cosine,
        targets,
        queries,
        visits.__getitem__,
        widths,
        shortlist=3,
        device="cpu",
        visited_batch=4,
        candidate_batch=2,
    )
    np.testing.assert_array_equal(batched.ranks, expected_ranks)
    np.testing.assert_array_equal(
        batched.target_scores.view(np.uint32),
        expected_scores.view(np.uint32),
    )
    np.testing.assert_array_equal(
        visited_set_maxsim_ranks(
            query_patches,
            gallery_patches,
            cosine,
            targets,
            queries,
            visits.__getitem__,
            widths,
            shortlist=3,
            visited_batch=4,
            candidate_batch=2,
        ),
        expected_ranks,
    )
    assert batched.ranks[0] == 1
    assert batched.ranks[2] == len(visits[2]) + 1
    assert np.isnan(batched.target_scores[2])


def test_padded_visits_never_compete_with_the_target() -> None:
    query_patches = np.zeros((1, 1, 2), dtype=np.float32)
    query_patches[0, 0] = [1.0, 0.0]
    gallery_patches = np.zeros((4, 1, 2), dtype=np.float32)
    gallery_patches[0, 0] = [4.0, 0.0]
    gallery_patches[2, 0] = [1.0, 0.0]
    gallery_patches[3, 0] = [0.5, 0.0]
    cosine = np.asarray([[0.1, 0.2, 0.9, 0.8]], dtype=np.float32)
    visits = (np.asarray([2, 3, 1]), np.asarray([2]))
    widths = np.asarray([3, 1], dtype=np.int64)
    ranks = visited_set_maxsim_ranks(
        query_patches,
        gallery_patches,
        cosine,
        [2],
        [0, 0],
        visits.__getitem__,
        widths,
        shortlist=3,
        visited_batch=2,
        candidate_batch=3,
    )
    single = [
        _row_visited_result(
            query_patches[0],
            gallery_patches,
            cosine[0],
            2,
            visit,
            shortlist=3,
            candidate_batch=3,
        )[0]
        for visit in visits
    ]
    assert single == [1, 1]
    np.testing.assert_array_equal(ranks, np.asarray(single))


def _bound_info(stem: Path) -> BoundCacheInfo:
    shapes = {"node_emb": (4, 2), "query_emb": (1, 2)}
    return BoundCacheInfo(stem, "bound", "image", shapes, {}, {})


def test_patch_cache_infers_patch_count_and_requires_float16(tmp_path: Path) -> None:
    stem = tmp_path / "patches"
    np.save(stem.with_suffix(".gallery.npy"), np.tile(np.array([1, 0], np.float16), (4, 5, 1)))
    np.save(stem.with_suffix(".query.npy"), np.tile(np.array([1, 0], np.float16), (1, 5, 1)))
    stem.with_suffix(".patch.json").write_text(
        json.dumps(
            {
                "modality": "image_patches",
                "bound_identity": "bound",
            }
        )
    )
    cache = load_patch_cache(stem, _bound_info(stem))
    assert cache.patch_count == 5
    assert cache.dimension == 2
    np.save(stem.with_suffix(".gallery.npy"), np.tile(np.array([1, 0], np.float32), (4, 5, 1)))
    np.save(stem.with_suffix(".query.npy"), np.tile(np.array([1, 0], np.float32), (1, 5, 1)))
    with pytest.raises(ValueError, match="patch dtype: expected float16, got float32"):
        load_patch_cache(stem, _bound_info(stem))


def test_patch_cache_checks_identity_when_a_sidecar_is_present(tmp_path: Path) -> None:
    """A sidecar is optional, but a sidecar naming another cache must fail."""
    stem = tmp_path / "patches"
    np.save(stem.with_suffix(".gallery.npy"), np.tile(np.array([1, 0], np.float16), (4, 5, 1)))
    np.save(stem.with_suffix(".query.npy"), np.tile(np.array([1, 0], np.float16), (1, 5, 1)))
    assert load_patch_cache(stem, _bound_info(stem)) is not None
    stem.with_suffix(".patch.json").write_text(
        json.dumps(
            {
                "modality": "image_patches",
                "bound_identity": "another-cache",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bound_identity: expected"):
        load_patch_cache(stem, _bound_info(stem))

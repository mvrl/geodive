"""Test traversal semantics against expected visits and ranks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from geodive.descent.search import (
    AttentionSamplingSearch,
    GreedyPathSearch,
    LevelSyncTopKSearch,
    ZoomSearchTransplantSearch,
    adaptive_order,
    beam_order,
    bestfirst_order,
    cosine_matrices,
    plain_rank,
)
from geodive.tree import PyramidTree

ROOT = Path(__file__).parents[2]
GOLDEN = json.loads((ROOT / "tests/fixtures/search_goldens.json").read_text())


def _digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(b"\\0")
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _packed_hash(rows: list[list[int]]) -> tuple[str, str, np.ndarray]:
    lengths = np.asarray([len(row) for row in rows], dtype=np.int64)
    offsets = np.empty(len(rows) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    nodes = np.concatenate([np.asarray(row, dtype=np.int64) for row in rows])
    return _digest(offsets, nodes), _digest(lengths), lengths


@pytest.fixture(scope="module")
def real_search_data(bound_cache_stem: Path):
    metadata = json.loads(bound_cache_stem.with_suffix(".json").read_text())
    with np.load(bound_cache_stem.with_suffix(".npz"), allow_pickle=False) as npz_file:
        nodes = np.asarray(npz_file["node_emb"], dtype=np.float32)
        queries = np.asarray(npz_file["query_emb"][:50], dtype=np.float32)
    tree = PyramidTree(metadata["node_ids"])
    return tree, cosine_matrices(queries, nodes, device="cpu")


@pytest.mark.parametrize("cap", [257, 1030, 2060, 5152])
@pytest.mark.reference
def test_bestfirst_matches_frozen_real_cache_orders(real_search_data, cap: int) -> None:
    tree, cosine = real_search_data
    view = tree.index_view()
    orders = np.asarray(
        [bestfirst_order(view.roots, view.children, cosine[row], cap) for row in range(50)],
        dtype=np.int64,
    )
    assert list(orders.shape) == GOLDEN["bestfirst"][str(cap)]["shape"]
    assert _digest(orders) == GOLDEN["bestfirst"][str(cap)]["sha256"]


@pytest.mark.parametrize("tau", [0.05, 0.1, 0.2])
@pytest.mark.reference
def test_adaptive_matches_frozen_real_cache_orders(real_search_data, tau: float) -> None:
    tree, cosine = real_search_data
    view = tree.index_view()
    expected = GOLDEN["adaptive"][str(tau)]
    orders = [
        adaptive_order(view.roots, view.children, cosine[row], cosine[row], tau, expected["cap"]) for row in range(20)
    ]
    order_hash, lengths_hash, lengths = _packed_hash(orders)
    assert order_hash == expected["sha256"]
    assert lengths_hash == expected["lengths_sha256"]
    assert (int(lengths.min()), int(lengths.max())) == (expected["min_length"], expected["max_length"])


@pytest.mark.parametrize("width", [16, 64])
@pytest.mark.reference
def test_beam_matches_frozen_real_cache_orders(real_search_data, width: int) -> None:
    tree, cosine = real_search_data
    view = tree.index_view()
    orders = [beam_order(view.roots, view.children, cosine[row], width) for row in range(50)]
    order_hash, lengths_hash, lengths = _packed_hash(orders)
    expected = GOLDEN["beam"][str(width)]
    assert order_hash == expected["sha256"]
    assert lengths_hash == expected["lengths_sha256"]
    assert (int(lengths.min()), int(lengths.max())) == (expected["min_length"], expected["max_length"])


def _synthetic_mechanism_case():
    nodes = ["0_0_0"]
    nodes.extend(f"1_{x}_{y}" for x in range(2) for y in range(2))
    nodes.extend(f"2_{x}_{y}" for x in range(4) for y in range(4))
    tree = PyramidTree(nodes)
    bound = np.linspace(-0.8, 1.2, len(nodes), dtype=np.float32)[None, :]
    retrieval = np.linspace(0.7, -0.7, len(nodes), dtype=np.float32)[None, :]
    return tree, bound, retrieval


@pytest.mark.parametrize(
    ("name", "strategy"),
    [
        ("attention_sampling", AttentionSamplingSearch(seed=7, temperature=0.2, ancestor_level=1)),
        ("levelsync_topk", LevelSyncTopKSearch(topk=2)),
        ("greedy_path", GreedyPathSearch()),
        ("zoomsearch_transplant", ZoomSearchTransplantSearch(threshold=0.55, depth_bias=0.3, max_branches=3)),
    ],
)
def test_mechanisms_match_expected_visits_and_counts(name, strategy) -> None:
    tree, bound, retrieval = _synthetic_mechanism_case()
    result = strategy.search(bound, retrieval, tree, tree.natural_roots(), k=len(tree.nodes), budget=8)
    expected = GOLDEN["synthetic_mechanisms"][name]
    assert _digest(result.visits[0]) == expected["visits_sha256"]
    assert [len(row) for row in result.visits] == expected["n_scored"]


def test_exact_cap_prefix_and_stable_ties() -> None:
    tree = PyramidTree(["0_0_0", *[f"1_{x}_{y}" for x in range(2) for y in range(2)]])
    view = tree.index_view()
    priority = np.ones(len(tree.nodes), dtype=np.float32)
    full = bestfirst_order(view.roots, view.children, priority, 5)
    assert full == [0, 1, 2, 3, 4]
    assert bestfirst_order(view.roots, view.children, priority, 3) == full[:3]
    result = LevelSyncTopKSearch(topk=2).search(
        priority[None],
        priority[None],
        tree,
        tree.natural_roots(),
        k=5,
        budget=3,
    )
    assert [len(row) for row in result.visits] == [5]


def test_capped_mechanism_keeps_tie_order_when_cap_is_nonbinding() -> None:
    nodes = ["0_0_0"]
    nodes.extend(f"1_{x}_{y}" for x in range(2) for y in range(2))
    nodes.extend(f"2_{x}_{y}" for x in range(4) for y in range(4))
    tree = PyramidTree(nodes)
    priority = np.ones((1, len(nodes)), dtype=np.float32)
    strategy = LevelSyncTopKSearch(topk=1)
    uncapped = strategy.search(
        priority,
        priority,
        tree,
        tree.natural_roots(),
        k=1,
        budget=None,
    ).visits[0]
    large_cap = strategy.search(
        priority,
        priority,
        tree,
        tree.natural_roots(),
        k=1,
        budget=len(nodes),
    ).visits[0]
    np.testing.assert_array_equal(uncapped, large_cap)


def test_adaptive_incumbent_and_plain_rank_contracts() -> None:
    cosine = np.asarray([0.3, 0.5, 0.5, 0.1], dtype=np.float32)
    assert plain_rank(cosine, 2, [0, 1, 2]) == (1, 1)
    assert plain_rank(cosine, 3, [0, 1, 2]) == (0, 4)


def test_order_argument_validation() -> None:
    with pytest.raises(ValueError, match="cap"):
        bestfirst_order([0, 1], [[], []], np.zeros(2), 1)


def test_attention_sampling_stays_within_supplied_roots() -> None:
    tree = PyramidTree(["0_0_0", "1_0_0", "0_1_0", "1_2_0"])
    scores = np.ones((1, 4), dtype=np.float32)
    result = AttentionSamplingSearch(seed=3).search(
        scores,
        scores,
        tree,
        ("0_0_0",),
        k=1,
        budget=2,
    )
    assert result.visits[0].tolist() == [0, 1]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_mechanism_search_rejects_nonfinite_scores(value: float) -> None:
    tree, bound, retrieval = _synthetic_mechanism_case()
    bound[0, 1] = value
    with pytest.raises(ValueError, match="score matrices: expected finite values"):
        AttentionSamplingSearch().search(
            bound,
            retrieval,
            tree,
            tree.natural_roots(),
            k=1,
            budget=8,
        )

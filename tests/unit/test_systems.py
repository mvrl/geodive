"""Test dynamic traversal and timing input accounting."""

from __future__ import annotations

import numpy as np

from geodive.comparisons.systems import (
    BatchedDynamicBeamSearch, ann_amortization, cached_exhaustive_query_seconds,
    serial_bestfirst_checkpoints,
)
from geodive.comparisons.adapter_overlap import build_eval_ancestor_index, build_eval_index, footprint_relation
from geodive.comparisons.cascade import cascade_visits


def test_serial_checkpoints_resume_pending_siblings_exactly() -> None:
    children = [[1, 2, 3, 4], [5, 6], [], [], [], [], []]
    priority = np.asarray([0, 10, 4, 3, 2, 1, 0.5], np.float32); calls = []

    def score(nodes):
        calls.append(list(nodes)); return priority[np.asarray(nodes, np.int64)]

    trace = serial_bestfirst_checkpoints([0], children, score, [3, 7], clock=lambda: 0.0)
    assert trace.n_scored == {3: 3, 7: 7}
    assert trace.visit_order == (0, 1, 2, 3, 4, 5, 6)
    assert [len(batch) for batch in calls] == [1, 2, 2, 2]


def test_dynamic_beam_reports_early_frontier_exhaustion() -> None:
    children = [[1, 2], [], [], []]; priority = np.asarray([0, 2, 1, -1], np.float32)
    score = lambda nodes: priority[np.asarray(nodes, np.int64)]
    trace = BatchedDynamicBeamSearch(64).checkpoints([0], children, score, [2, 4], clock=lambda: 0.0)
    assert trace.terminated_early
    assert trace.n_scored == {2: 2, 4: 3}


def test_cached_exhaustive_timing() -> None:
    gallery, queries = np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)[:2]
    values = cached_exhaustive_query_seconds(gallery, queries, warmup=1, repeats=2)
    assert len(values) == 2 and all(value >= 0 for value in values)


def test_ann_amortization_cascade_and_footprint_cost_bases() -> None:
    amortized = ann_amortization(0.01)
    assert np.isclose(amortized["seconds_per_query"]["10"], 4.5)
    cheap = np.asarray([[0.9, 0.8, 0.1]], np.float32)
    expensive = np.asarray([[0.1, 0.9, 1.0]], np.float32)
    np.testing.assert_array_equal(cascade_visits(cheap, expensive, 2), [[1, 0]])
    index = build_eval_index(["16_100_200"]); ancestors = build_eval_ancestor_index(index)
    assert footprint_relation((15, 50, 100), index, ancestors) == "training_tile_is_ancestor"
    assert footprint_relation((18, 400, 800), index, ancestors) == "training_tile_is_descendant"

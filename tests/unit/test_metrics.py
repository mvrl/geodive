"""Test strict ranks, retrieval summaries, and typed bucket families."""

from __future__ import annotations

import numpy as np
import pytest

from geodive.metrics import (
    CALIBRATION_BUCKETS,
    FLAT_SIZE_BUCKETS,
    PIXEL_AREA_BUCKETS,
    POLICY_SIZE_BUCKETS,
    assign_size_buckets,
    compute_map_at_k,
    evaluate,
    mean_reciprocal_rank,
    recall_at_k,
    strict_ranks,
)


def test_strict_ranks_do_not_penalize_ties() -> None:
    scores = np.asarray([[0.5, 0.5, 0.2], [0.9, 0.1, 0.2]], dtype=np.float32)
    np.testing.assert_array_equal(strict_ranks(scores, [1, 2]), [1, 2])


def test_recall_mrr_and_map() -> None:
    ranks = np.asarray([1, 2, 3, 0])
    assert recall_at_k(ranks, 1) == pytest.approx(0.25)
    assert recall_at_k(ranks, 3) == pytest.approx(0.75)
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 0.5 + 1 / 3) / 4)
    topk = np.asarray([[5, 1, 2], [3, 9, 0], [7, 8, 4], [0, 1, 2]])
    assert compute_map_at_k(topk, [5, 9, 4, 99], 3) == pytest.approx((1 + 0.5 + 1 / 3) / 4)


def test_flat_evaluate_surviving_contract() -> None:
    topk = np.asarray([[5, 1, 2], [3, 9, 0], [7, 8, 4], [0, 1, 2]])
    result = evaluate(topk, [5, 9, 4, 99], k_values=[1, 3])
    assert result["overall"]["recall@1"] == pytest.approx(0.25)
    assert result["overall"]["recall@3"] == pytest.approx(0.75)
    assert result["overall"]["mAP"] == pytest.approx((1 + 0.5 + 1 / 3) / 4)
    assert result["overall"]["n"] == 4


def test_flat_size_and_small_object_slices() -> None:
    topk = np.asarray([[0], [1], [9]])
    result = evaluate(topk, [0, 1, 2], [0.005, 0.20, 0.02], k_values=[1])
    assert result["by_size"]["<1%"]["n"] == 1
    assert result["by_size"][">15%"]["n"] == 1
    assert result["small_object"]["n"] == 2
    assert result["small_object"]["recall@1"] == pytest.approx(0.5)
    assert assign_size_buckets([0.0, 0.005, 0.01, 0.05, 0.15, 1.0]).tolist() == [0, 0, 1, 2, 3, 3]


def test_bucket_axes_remain_distinct() -> None:
    assert FLAT_SIZE_BUCKETS.assign([0.015, 0.04, 0.07]).tolist() == [1, 1, 2]
    assert POLICY_SIZE_BUCKETS.assign([0.015, 0.04, 0.07]).tolist() == [1, 2, 3]
    assert PIXEL_AREA_BUCKETS.assign([127, 128, 299, 300, 2400]).tolist() == [-1, 0, 0, 1, 4]
    assert CALIBRATION_BUCKETS.assign([1, 2, 7, 8, 511, 512]).tolist() == [-1, 0, 0, 1, 3, 4]
    assert len({spec.axis for spec in (FLAT_SIZE_BUCKETS, POLICY_SIZE_BUCKETS, PIXEL_AREA_BUCKETS, CALIBRATION_BUCKETS)}) == 4

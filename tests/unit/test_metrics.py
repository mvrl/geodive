"""Test retrieval summaries and typed bucket families."""

from __future__ import annotations

import numpy as np
import pytest

from geodive.metrics import (
    PIXEL_AREA_BUCKETS,
    POLICY_SIZE_BUCKETS,
    mean_reciprocal_rank,
    retrieval_metrics,
    strict_ranks,
)


def test_strict_ranks_do_not_penalize_ties() -> None:
    scores = np.asarray([[0.5, 0.5, 0.2], [0.9, 0.1, 0.2]], dtype=np.float32)
    np.testing.assert_array_equal(strict_ranks(scores, [1, 2]), [1, 2])


def test_miss_masked_summary_uses_percentage_point_mrr() -> None:
    metrics = retrieval_metrics([1, 1, 0], [1, 2, 1], [1, 5, 10])
    assert metrics.summary() == {
        "reach": 66.67, "R@1": 33.33, "R@5": 66.67, "R@10": 66.67,
        "MRR": 50.0, "n": 3,
    }
    assert mean_reciprocal_rank([1, 2, 0]) == pytest.approx(0.5)


def test_bucket_axes_remain_distinct() -> None:
    assert POLICY_SIZE_BUCKETS.assign([0.015, 0.04, 0.07]).tolist() == [1, 2, 3]
    assert PIXEL_AREA_BUCKETS.assign([127, 128, 299, 300, 2400]).tolist() == [-1, 0, 0, 1, 4]
    assert POLICY_SIZE_BUCKETS.axis != PIXEL_AREA_BUCKETS.axis

"""Test retrieval summaries and typed bucket families."""

from __future__ import annotations

import numpy as np
import pytest

from geodive.metrics import (
    OBJECT_SIZE_BUCKETS,
    PIXEL_AREA_BUCKETS,
    POLICY_SIZE_BUCKETS,
    BucketAxis,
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


@pytest.mark.parametrize("target", [-1, 3])
def test_strict_ranks_reject_out_of_range_targets(target: int) -> None:
    with pytest.raises(ValueError, match="targets: expected indices"):
        strict_ranks(np.zeros((1, 3)), [target])


@pytest.mark.parametrize(
    ("reached", "ranks"),
    [([[1]], [1]), ([1, 0], [1])],
)
def test_retrieval_metrics_requires_aligned_vectors(reached, ranks) -> None:
    with pytest.raises(ValueError, match="aligned one-dimensional values"):
        retrieval_metrics(reached, ranks, [1])


@pytest.mark.parametrize("cutoff", [0, -1])
def test_retrieval_metrics_requires_positive_cutoffs(cutoff: int) -> None:
    with pytest.raises(ValueError, match="k_values: expected positive integers"):
        retrieval_metrics([1], [1], [cutoff])


def test_bucket_axes_remain_distinct() -> None:
    assert OBJECT_SIZE_BUCKETS.assign([0.015, 0.04, 0.07]).tolist() == [1, 2, 3]
    assert PIXEL_AREA_BUCKETS.assign([127, 128, 299, 300, 2400]).tolist() == [-1, 0, 0, 1, 4]
    assert OBJECT_SIZE_BUCKETS.axis != PIXEL_AREA_BUCKETS.axis


def test_object_size_bucket_compatibility_aliases_preserve_values() -> None:
    assert POLICY_SIZE_BUCKETS is OBJECT_SIZE_BUCKETS
    assert BucketAxis.POLICY_FRACTION is BucketAxis.OBJECT_SIZE_FRACTION
    assert BucketAxis.OBJECT_SIZE_FRACTION.value == "policy_fraction"
    assert OBJECT_SIZE_BUCKETS.assign([-1.0, 0.01, 0.02, 0.05]).tolist() == [0, 1, 2, 3]

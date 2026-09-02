"""Verify Blom calibration and distinct subtree-size bucket contracts."""

from __future__ import annotations

import numpy as np
import pytest

from geodive.bounds.calibration import (
    CALIBRATION_BUCKETS,
    SIZE_BUCKETS,
    apply_bucket_constants,
    bucket_label,
    fit_bucket_constants,
    fit_true_blom_calibration,
    kappa_blom,
    permute_within_groups,
    sample_evt_pairs,
    summarize_calibration,
    summarize_gap_reference,
)
from geodive.tree import PyramidTree


def test_kappa_blom_fixed_values_and_scalar_contract() -> None:
    sizes = np.asarray([1.0, 2.0, 5.0, 21.0, 341.0])
    expected = np.asarray([0.0, 0.5894558, 1.1797611, 1.8895099, 2.9058129])
    np.testing.assert_allclose(kappa_blom(sizes), expected, atol=1e-6, rtol=0)
    assert isinstance(kappa_blom(4), float)
    with pytest.raises(ValueError, match="expected values at least one"):
        kappa_blom(0)


def test_bucket_ladders_remain_distinct_and_half_open() -> None:
    assert SIZE_BUCKETS[-1] == (128.0, float("inf"))
    assert CALIBRATION_BUCKETS[-2:] == ((128.0, 512.0), (512.0, float("inf")))
    assert [bucket_label(*edge) for edge in CALIBRATION_BUCKETS] == [
        "2-8", "8-32", "32-128", "128-512", "512-inf",
    ]
    cells = fit_bucket_constants(
        np.asarray([1, 2, 3, 4, 7]),
        np.asarray([0.0, 0.2, 0.4, 0.7, 0.9]),
        buckets=((1.0, 2.0), (2.0, 4.0), (4.0, 8.0)), quantile=0.5,
    )
    np.testing.assert_allclose(
        apply_bucket_constants(np.asarray([1, 2, 3, 4, 7]), cells),
        [0.0, 0.3, 0.3, 0.8, 0.8],
    )


def test_permutation_is_deterministic_and_group_local() -> None:
    values = np.asarray([1, 4, 16, 2, 8, 32, 7])
    groups = np.asarray([10, 10, 10, 11, 11, 11, 12])
    first = permute_within_groups(values, groups, seed=19)
    second = permute_within_groups(values, groups, seed=19)
    np.testing.assert_array_equal(first, second)
    for group in np.unique(groups):
        np.testing.assert_array_equal(
            np.sort(first[groups == group]), np.sort(values[groups == group])
        )


def test_calibration_and_gap_summaries_share_pair_buckets() -> None:
    sizes = np.asarray([[2.0, 4.0, 8.0, 16.0]])
    mean = np.asarray([[0.1, 0.2, 0.3, 0.4]])
    sigma = np.asarray([[0.2, 0.2, 0.3, 0.3]])
    maximum = mean + sigma * np.asarray(kappa_blom(sizes))
    fit = fit_true_blom_calibration(mean, sigma, maximum, sizes)
    assert fit["offset_hat"] == pytest.approx(0.0, abs=1e-12)
    summary = summarize_calibration(fit, sizes, minimum_pairs=1)
    gaps = summarize_gap_reference(maximum - mean, sizes, minimum_pairs=1)
    assert set(summary) == set(gaps) == {"2-8", "8-32"}


def test_sample_evt_pairs_uses_inclusive_internal_subtrees() -> None:
    tree = PyramidTree(["0_0_0", "1_0_0", "1_0_1"])
    nodes = np.eye(3, dtype=np.float32)
    queries = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    pairs = sample_evt_pairs(
        nodes, queries, tree, n_queries=2, n_nodes=1, seed=0, threads=1
    )
    assert pairs["mu"].shape == (2, 1)
    np.testing.assert_array_equal(pairs["subtree_size"], np.full((2, 1), 3.0))

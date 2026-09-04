"""Provide retrieval summaries and typed report stratification axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from geodive.protocol import paired_site_bootstrap


class BucketAxis(str, Enum):
    """Name each non-interchangeable report stratification axis."""

    OBJECT_SIZE_FRACTION = "policy_fraction"
    PIXEL_AREA = "pixel_area"


@dataclass(frozen=True)
class Bucket:
    """Describe one half-open numeric bucket."""

    key: str
    label: str
    lower: float
    upper: float


@dataclass(frozen=True)
class BucketSpec:
    """Bind a complete bucket family to its semantic axis."""

    axis: BucketAxis
    buckets: tuple[Bucket, ...]
    clamp: bool = False

    def assign(self, values: Sequence[float]) -> np.ndarray:
        """Return bucket indices, using -1 outside non-clamped axes."""
        array = np.asarray(values, dtype=np.float64)
        result = np.full(array.shape, -1, dtype=np.int64)
        for index, bucket in enumerate(self.buckets):
            result[(array >= bucket.lower) & (array < bucket.upper)] = index
        if self.clamp and self.buckets:
            result[array < self.buckets[0].lower] = 0
            result[array >= self.buckets[-1].upper] = len(self.buckets) - 1
        return result


@dataclass(frozen=True)
class RetrievalMetrics:
    """Hold per-query retrieval values and their percentage-point summary."""

    vectors: Mapping[str, np.ndarray]

    def summary(self, decimals: int = 2) -> dict[str, float | int]:
        """Return display metrics with MRR fixed to three decimal places."""
        output = {
            name: round(100.0 * float(values.mean()), decimals)
            for name, values in self.vectors.items()
            if name != "MRR"
        }
        output["MRR"] = round(100.0 * float(self.vectors["MRR"].mean()), 3)
        output["n"] = int(len(self.vectors["reach"]))
        return output


OBJECT_SIZE_BUCKETS = BucketSpec(
    BucketAxis.OBJECT_SIZE_FRACTION,
    (
        Bucket("lt1", "<1%", 0.0, 0.01),
        Bucket("1-2", "1-2%", 0.01, 0.02),
        Bucket("2-5", "2-5%", 0.02, 0.05),
        Bucket("ge5", ">=5%", 0.05, float("inf")),
    ),
    clamp=True,
)

PIXEL_AREA_BUCKETS = BucketSpec(
    BucketAxis.PIXEL_AREA,
    (
        Bucket("128-300", "[128, 300)", 128.0, 300.0),
        Bucket("300-600", "[300, 600)", 300.0, 600.0),
        Bucket("600-1200", "[600, 1200)", 600.0, 1200.0),
        Bucket("1200-2400", "[1200, 2400)", 1200.0, 2400.0),
        Bucket("2400-inf", "[2400, inf)", 2400.0, float("inf")),
    ),
)


def strict_ranks(scores: np.ndarray, targets: Sequence[int]) -> np.ndarray:
    """Rank each target as one plus the count of strictly greater scores."""
    matrix = np.asarray(scores)
    target = np.asarray(targets, dtype=np.int64)
    expected = (matrix.shape[0],) if matrix.ndim == 2 else "[Q]"
    if matrix.ndim != 2 or target.shape != expected:
        raise ValueError(f"targets: expected shape {expected}, got {target.shape}")
    if np.any((target < 0) | (target >= matrix.shape[1])):
        raise ValueError(f"targets: expected indices in [0, {matrix.shape[1]}), got invalid values")
    target_score = matrix[np.arange(len(matrix)), target]
    return (matrix > target_score[:, None]).sum(axis=1).astype(np.int64) + 1


def retrieval_metrics(
    reached: Sequence[int | bool],
    ranks: Sequence[int],
    k_values: Sequence[int],
) -> RetrievalMetrics:
    """Build miss-masked per-query retrieval vectors for summaries and pairs."""
    reached_values = np.asarray(reached, dtype=np.bool_)
    rank_values = np.asarray(ranks, dtype=np.int64)
    if reached_values.ndim != 1 or rank_values.shape != reached_values.shape:
        raise ValueError(
            f"reached and ranks: expected aligned one-dimensional values, "
            f"got {reached_values.shape} and {rank_values.shape}"
        )
    cutoffs = tuple(int(value) for value in k_values)
    if any(value <= 0 for value in cutoffs):
        raise ValueError(f"k_values: expected positive integers, got {cutoffs}")
    reciprocal = np.zeros(rank_values.shape, dtype=np.float64)
    np.divide(1.0, rank_values, out=reciprocal, where=reached_values & (rank_values > 0))
    vectors = {"reach": reached_values.astype(np.float64)}
    vectors.update({f"R@{value}": (reached_values & (rank_values <= value)).astype(np.float64) for value in cutoffs})
    vectors["MRR"] = reciprocal
    return RetrievalMetrics(vectors)


def retrieval_summary_schema() -> dict[str, str | int]:
    """Describe the common unit, miss, and MRR display contracts."""
    return {
        "unit": "percentage_points",
        "miss_policy": "zero",
        "MRR_decimals": 3,
    }


PERCENTAGE_SCALE = 100.0


def arm_budget_mask(
    arms: np.ndarray,
    budgets: np.ndarray,
    arm_index: int,
    budget: float,
    *,
    atol: float,
    rtol: float,
) -> np.ndarray:
    """Select the rows of one arm at one budget under the caller's tolerance."""
    return (np.asarray(arms) == arm_index) & np.isclose(
        np.asarray(budgets),
        budget,
        atol=atol,
        rtol=rtol,
    )


def paired_percentage_cell(
    site: np.ndarray,
    left: Mapping[str, np.ndarray],
    right: Mapping[str, np.ndarray],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap every paired metric difference in percentage points."""
    return {
        name: paired_site_bootstrap(
            site,
            left[name],
            right[name],
            n_boot=n_boot,
            seed=seed,
            scale=PERCENTAGE_SCALE,
        ).as_dict()
        for name in left
    }


__all__ = [
    "Bucket",
    "BucketAxis",
    "BucketSpec",
    "OBJECT_SIZE_BUCKETS",
    "PERCENTAGE_SCALE",
    "PIXEL_AREA_BUCKETS",
    "RetrievalMetrics",
    "arm_budget_mask",
    "paired_percentage_cell",
    "retrieval_metrics",
    "retrieval_summary_schema",
    "strict_ranks",
]

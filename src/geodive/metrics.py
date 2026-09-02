"""Provide flat retrieval metrics and distinct typed stratification axes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np


class BucketAxis(str, Enum):
    """Name each non-interchangeable paper stratification axis."""

    FLAT_FRACTION = "flat_fraction"
    POLICY_FRACTION = "policy_fraction"
    PIXEL_AREA = "pixel_area"
    CALIBRATION_SUBTREE = "calibration_subtree"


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


FLAT_SIZE_BUCKETS = BucketSpec(
    BucketAxis.FLAT_FRACTION,
    (
        Bucket("lt1", "<1%", 0.0, 0.01),
        Bucket("1-5", "1-5%", 0.01, 0.05),
        Bucket("5-15", "5-15%", 0.05, 0.15),
        Bucket("gt15", ">15%", 0.15, 1.01),
    ),
    clamp=True,
)

POLICY_SIZE_BUCKETS = BucketSpec(
    BucketAxis.POLICY_FRACTION,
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

CALIBRATION_BUCKETS = BucketSpec(
    BucketAxis.CALIBRATION_SUBTREE,
    (
        Bucket("2-8", "[2, 8)", 2.0, 8.0),
        Bucket("8-32", "[8, 32)", 8.0, 32.0),
        Bucket("32-128", "[32, 128)", 32.0, 128.0),
        Bucket("128-512", "[128, 512)", 128.0, 512.0),
        Bucket("512-inf", "[512, inf)", 512.0, float("inf")),
    ),
)

SIZE_BUCKET_EDGES = tuple(bucket.lower for bucket in FLAT_SIZE_BUCKETS.buckets) + (1.01,)
SIZE_BUCKET_LABELS = tuple(bucket.label for bucket in FLAT_SIZE_BUCKETS.buckets)
SMALL_OBJECT_MAX_FRAC = 0.05


def strict_ranks(scores: np.ndarray, targets: Sequence[int]) -> np.ndarray:
    """Rank each target as one plus the count of strictly greater scores."""
    matrix = np.asarray(scores)
    target = np.asarray(targets, dtype=np.int64)
    if matrix.ndim != 2 or target.shape != (matrix.shape[0],):
        raise ValueError(f"targets: expected shape {(matrix.shape[0],) if matrix.ndim == 2 else '[Q]'}, got {target.shape}")
    if np.any((target < 0) | (target >= matrix.shape[1])):
        raise ValueError(f"targets: expected indices in [0, {matrix.shape[1]}), got invalid values")
    target_score = matrix[np.arange(len(matrix)), target]
    return (matrix > target_score[:, None]).sum(axis=1).astype(np.int64) + 1


def ranks_from_retrieved(retrieved: np.ndarray, targets: Sequence[int]) -> np.ndarray:
    """Return one-indexed target positions with zero for missing targets."""
    indices = np.asarray(retrieved)
    target = np.asarray(targets, dtype=np.int64)
    if indices.ndim != 2 or target.shape != (indices.shape[0],):
        raise ValueError(f"targets: expected one per retrieved row, got {target.shape}")
    matches = indices == target[:, None]
    ranks = np.zeros(len(indices), dtype=np.int64)
    present = matches.any(axis=1)
    ranks[present] = matches[present].argmax(axis=1) + 1
    return ranks


def recall_at_k(ranks: Sequence[int], k: int) -> float:
    """Return the fraction of positive ranks no greater than k."""
    values = np.asarray(ranks, dtype=np.int64)
    if values.ndim != 1 or k <= 0:
        raise ValueError(f"ranks: expected one-dimensional values and positive k, got {values.shape} and {k}")
    return float(((values > 0) & (values <= int(k))).mean()) if len(values) else 0.0


def recalls_at_k(ranks: Sequence[int], k_values: Sequence[int]) -> dict[str, float]:
    """Return recall values keyed by their integer cutoff."""
    return {f"recall@{int(k)}": recall_at_k(ranks, int(k)) for k in k_values}


def mean_reciprocal_rank(ranks: Sequence[int]) -> float:
    """Return mean reciprocal rank with non-positive ranks treated as misses."""
    values = np.asarray(ranks, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"ranks: expected one-dimensional values, got {values.shape}")
    reciprocal = np.zeros(values.shape, dtype=np.float64)
    np.divide(1.0, values, out=reciprocal, where=values > 0)
    return float(reciprocal.mean()) if len(values) else 0.0


def compute_mrr(retrieved_indices: np.ndarray, ground_truth_indices: Sequence[int]) -> float:
    """Compute one-target mean reciprocal rank from retrieved indices."""
    return mean_reciprocal_rank(ranks_from_retrieved(retrieved_indices, ground_truth_indices))


def mean_average_precision(retrieved: np.ndarray, targets: Sequence[int], k: int | None = None) -> float:
    """Return one-target mean average precision at the requested depth."""
    indices = np.asarray(retrieved)
    if indices.ndim != 2:
        raise ValueError(f"retrieved: expected two-dimensional indices, got {indices.shape}")
    depth = indices.shape[1] if k is None else min(int(k), indices.shape[1])
    if depth <= 0:
        raise ValueError(f"k: expected positive retrieval depth, got {k}")
    return mean_reciprocal_rank(ranks_from_retrieved(indices[:, :depth], targets))


def compute_recall_at_k(
    retrieved_indices: np.ndarray,
    ground_truth_indices: Sequence[int],
    k_values: Sequence[int] = (1, 5, 10, 50, 100),
) -> dict[str, float]:
    """Compute exact one-target recall at each available retrieval depth."""
    retrieved = np.asarray(retrieved_indices)
    if retrieved.ndim != 2:
        raise ValueError(f"retrieved_indices: expected two-dimensional indices, got {retrieved.shape}")
    if any(int(k) > retrieved.shape[1] for k in k_values):
        requested = max(int(k) for k in k_values)
        raise ValueError(f"k_values: expected maximum at most {retrieved.shape[1]}, got {requested}")
    ranks = ranks_from_retrieved(retrieved, ground_truth_indices)
    return recalls_at_k(ranks, k_values)


def compute_map_at_k(topk_idx: np.ndarray, gt_idx: Sequence[int], k: int) -> float:
    """Compute one-target mAP at k."""
    return mean_average_precision(topk_idx, gt_idx, k)


def assign_size_buckets(
    size_fracs: Sequence[float], edges: Sequence[float] = SIZE_BUCKET_EDGES
) -> np.ndarray:
    """Assign flat-evaluation size buckets under custom half-open edges."""
    edge_array = np.asarray(edges, dtype=np.float64)
    if edge_array.ndim != 1 or len(edge_array) < 2 or np.any(np.diff(edge_array) <= 0):
        raise ValueError(f"edges: expected increasing one-dimensional boundaries, got {edge_array.tolist()}")
    result = np.digitize(np.asarray(size_fracs, dtype=np.float64), edge_array, right=False) - 1
    return np.clip(result, 0, len(edge_array) - 2)


def _metric_block(retrieved: np.ndarray, targets: np.ndarray, k_values: Sequence[int]) -> dict[str, float | int]:
    ranks = ranks_from_retrieved(retrieved, targets)
    output: dict[str, float | int] = recalls_at_k(ranks, k_values)
    output["mAP"] = mean_reciprocal_rank(ranks)
    output["n"] = len(targets)
    return output


def evaluate(
    topk_idx: np.ndarray,
    gt_idx: Sequence[int],
    size_fracs: Sequence[float] | None = None,
    *,
    target_ranks: Sequence[int] | None = None,
    k_values: Sequence[int] = (1, 5, 10, 50),
) -> dict[str, object]:
    """Assemble overall and flat-size retrieval summaries."""
    retrieved = np.asarray(topk_idx)
    targets = np.asarray(gt_idx, dtype=np.int64)
    if retrieved.ndim != 2 or targets.shape != (retrieved.shape[0],):
        raise ValueError(f"gt_idx: expected shape {(retrieved.shape[0],)}, got {targets.shape}")
    if any(int(k) > retrieved.shape[1] for k in k_values):
        raise ValueError(f"k_values: expected cutoffs at most {retrieved.shape[1]}, got {list(k_values)}")
    overall = _metric_block(retrieved, targets, k_values)
    if target_ranks is not None:
        exact = np.asarray(target_ranks, dtype=np.int64)
        if exact.shape != targets.shape:
            raise ValueError(f"target_ranks: expected shape {targets.shape}, got {exact.shape}")
        overall["mAP"] = mean_reciprocal_rank(exact)
    output: dict[str, object] = {"overall": overall}
    if size_fracs is None:
        return output
    fractions = np.asarray(size_fracs, dtype=np.float64)
    if fractions.shape != targets.shape:
        raise ValueError(f"size_fracs: expected shape {targets.shape}, got {fractions.shape}")
    assigned = FLAT_SIZE_BUCKETS.assign(fractions)
    output["by_size"] = {
        bucket.label: _metric_block(retrieved[assigned == index], targets[assigned == index], k_values)
        for index, bucket in enumerate(FLAT_SIZE_BUCKETS.buckets)
    }
    small = fractions < SMALL_OBJECT_MAX_FRAC
    output["small_object"] = _metric_block(retrieved[small], targets[small], k_values)
    return output


__all__ = [
    "Bucket",
    "BucketAxis",
    "BucketSpec",
    "CALIBRATION_BUCKETS",
    "FLAT_SIZE_BUCKETS",
    "PIXEL_AREA_BUCKETS",
    "POLICY_SIZE_BUCKETS",
    "SIZE_BUCKET_EDGES",
    "SIZE_BUCKET_LABELS",
    "SMALL_OBJECT_MAX_FRAC",
    "assign_size_buckets",
    "compute_map_at_k",
    "compute_mrr",
    "compute_recall_at_k",
    "evaluate",
    "mean_average_precision",
    "mean_reciprocal_rank",
    "ranks_from_retrieved",
    "recall_at_k",
    "recalls_at_k",
    "strict_ranks",
]

"""Compute subtree-size constants and Blom calibration references."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from scipy.special import ndtri

from geodive.tree import PyramidTree, subtree_members

SIZE_BUCKETS = (
    (1.0, 2.0),
    (2.0, 8.0),
    (8.0, 32.0),
    (32.0, 128.0),
    (128.0, float("inf")),
)
CALIBRATION_BUCKETS = (
    (2.0, 8.0),
    (8.0, 32.0),
    (32.0, 128.0),
    (128.0, 512.0),
    (512.0, float("inf")),
)


def bucket_label(lower: float, upper: float) -> str:
    """Return the stable half-open subtree-size bucket label."""
    high = int(upper) if np.isfinite(upper) else "inf"
    return f"{int(lower)}-{high}"


def kappa_blom(subtree_size: np.ndarray | float) -> np.ndarray | float:
    """Return Blom's expected Normal maximum scale for sample size n."""
    values = np.asarray(subtree_size, dtype=np.float64)
    if np.any(values < 1.0):
        raise ValueError(f"subtree_size: expected values at least one, got {values.min()}")
    result = ndtri((values - 0.375) / (values + 0.25))
    result = np.where(values == 1.0, 0.0, result)
    if values.ndim == 0:
        return float(result)
    return np.asarray(result, dtype=np.float64)


def permute_within_groups(
    values: np.ndarray, groups: np.ndarray, *, seed: int = 0
) -> np.ndarray:
    """Return a deterministic permutation restricted to each group."""
    data, labels = np.asarray(values), np.asarray(groups)
    if data.ndim != 1 or labels.ndim != 1 or len(data) != len(labels):
        raise ValueError(
            f"values: expected aligned one-dimensional arrays, got {data.shape} and {labels.shape}"
        )
    rng = np.random.default_rng(int(seed))
    output = data.copy()
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        output[indices] = data[indices[rng.permutation(len(indices))]]
    return output


def fit_bucket_constants(
    subtree_size: np.ndarray,
    residual: np.ndarray,
    *,
    buckets: Sequence[tuple[float, float]] = SIZE_BUCKETS,
    quantile: float = 0.99,
) -> list[dict[str, float | int | str | None]]:
    """Fit one pinball-optimal residual constant per size bucket."""
    sizes = np.asarray(subtree_size, dtype=np.float64)
    values = np.asarray(residual, dtype=np.float64)
    if sizes.ndim != 1 or values.shape != sizes.shape:
        raise ValueError(
            f"residual: expected shape {sizes.shape} aligned with subtree_size, got {values.shape}"
        )
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile: expected value in [0, 1], got {quantile}")
    cells = []
    for lower, upper in buckets:
        mask = (sizes >= lower) & (sizes < upper)
        if mask.any():
            constant = float(np.quantile(values[mask], quantile))
        elif lower <= 1.0 < upper:
            constant = 0.0
        else:
            raise ValueError(
                f"bucket[{bucket_label(lower, upper)}]: expected fitting rows, got empty"
            )
        cells.append({
            "label": bucket_label(lower, upper), "lo": float(lower),
            "hi": None if not np.isfinite(upper) else float(upper),
            "c": constant, "n_fit": int(mask.sum()),
        })
    return cells


def apply_bucket_constants(
    subtree_size: np.ndarray, cells: Sequence[dict[str, float | int | str | None]]
) -> np.ndarray:
    """Map fitted bucket constants onto a node-aligned size vector."""
    sizes = np.asarray(subtree_size, dtype=np.float64)
    output = np.full(sizes.shape, np.nan, dtype=np.float32)
    for cell in cells:
        lower = float(cell["lo"])
        upper = float("inf") if cell["hi"] is None else float(cell["hi"])
        output[(sizes >= lower) & (sizes < upper)] = float(cell["c"])
    if not np.isfinite(output).all():
        missing = np.unique(sizes[~np.isfinite(output)])
        raise ValueError(f"cells: expected complete size coverage, got missing {missing[:10].tolist()}")
    return output


def _sample_indices(
    query_count: int, internal: np.ndarray, n_queries: int, n_nodes: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if n_queries <= 0 or n_nodes <= 0:
        raise ValueError(
            f"sample_sizes: expected positive values, got {n_queries} and {n_nodes}"
        )
    rng = np.random.default_rng(int(seed))
    query_index = np.asarray(
        rng.choice(query_count, min(n_queries, query_count), replace=False), dtype=np.int64
    )
    node_index = internal[
        rng.choice(len(internal), min(n_nodes, len(internal)), replace=False)
    ]
    return query_index, node_index


def sample_evt_pairs(
    node_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    tree: PyramidTree,
    *,
    n_queries: int = 300,
    n_nodes: int = 2500,
    seed: int = 0,
    threads: int = 8,
) -> dict[str, np.ndarray]:
    """Sample query-internal-node pairs and compute exact subtree moments."""
    if threads <= 0:
        raise ValueError(f"threads: expected positive integer, got {threads}")
    torch.set_num_threads(int(threads))
    nodes = np.asarray(node_embeddings, dtype=np.float32)
    queries = np.asarray(query_embeddings, dtype=np.float32)
    members = subtree_members(tree)
    internal = np.asarray(
        [index for index, values in enumerate(members) if len(values) > 1], dtype=np.int64
    )
    if not len(internal):
        raise ValueError("tree: expected internal nodes, got empty")
    query_index, node_index = _sample_indices(
        len(queries), internal, n_queries, n_nodes, seed
    )
    with torch.inference_mode():
        gallery = torch.as_tensor(nodes, device="cpu")
        cosine = torch.as_tensor(queries[query_index], device="cpu") @ gallery.T
        mu = torch.empty((len(query_index), len(node_index)), dtype=cosine.dtype)
        sigma, maximum = torch.empty_like(mu), torch.empty_like(mu)
        subtree_size = np.empty(len(node_index), dtype=np.float64)
        for column, node in enumerate(node_index):
            member_index = torch.as_tensor(
                np.array(members[int(node)], dtype=np.int64, copy=True), dtype=torch.long
            )
            descendants = cosine[:, member_index]
            mu[:, column] = descendants.mean(1)
            sigma[:, column] = descendants.std(1)
            maximum[:, column] = descendants.max(1).values
            subtree_size[column] = len(members[int(node)])
        anchor = cosine[:, torch.as_tensor(node_index, dtype=torch.long)]
    shape = (len(query_index), len(node_index))
    return {
        "mu": mu.numpy().astype(np.float64), "sigma": sigma.numpy().astype(np.float64),
        "maximum": maximum.numpy().astype(np.float64),
        "anchor": anchor.numpy().astype(np.float64),
        "subtree_size": np.broadcast_to(subtree_size[None, :], shape),
        "query_idx": query_index, "node_idx": node_index,
    }


def fit_true_blom_calibration(
    mu: np.ndarray, sigma: np.ndarray, maximum: np.ndarray, subtree_size: np.ndarray
) -> dict[str, np.ndarray | float | None]:
    """Fit a fixed-slope additive offset around the true Blom reference."""
    mean = np.asarray(mu, dtype=np.float64)
    spread = np.asarray(sigma, dtype=np.float64)
    observed = np.asarray(maximum, dtype=np.float64)
    sizes = np.asarray(subtree_size, dtype=np.float64)
    if not (mean.shape == spread.shape == observed.shape == sizes.shape) or not mean.size:
        raise ValueError(
            f"calibration: expected non-empty aligned arrays, got {mean.shape}, {spread.shape}, {observed.shape}, {sizes.shape}"
        )
    empirical = (observed - mean) / np.maximum(spread, 1e-6)
    reference = np.asarray(kappa_blom(sizes), dtype=np.float64)
    finite = np.isfinite(empirical) & np.isfinite(reference)
    if not finite.any():
        raise ValueError("calibration: expected finite kappa pairs, got none")
    offset = float(np.mean(empirical[finite] - reference[finite]))
    blom_prediction = mean + reference * spread
    offset_prediction = mean + (reference + offset) * spread
    correlation = None
    if np.std(blom_prediction) > 0.0 and np.std(observed) > 0.0:
        correlation = float(np.corrcoef(blom_prediction.ravel(), observed.ravel())[0, 1])
    return {
        "kappa_emp": empirical, "kappa_blom": reference, "offset_hat": offset,
        "mae_blom": float(np.mean(np.abs(blom_prediction - observed))),
        "mae_blom_plus_offset": float(np.mean(np.abs(offset_prediction - observed))),
        "corr_blom_max": correlation,
    }


def summarize_calibration(
    calibration: dict[str, np.ndarray | float | None],
    subtree_size: np.ndarray,
    *,
    buckets: Sequence[tuple[float, float]] = CALIBRATION_BUCKETS,
    minimum_pairs: int = 100,
) -> dict[str, dict[str, float | int]]:
    """Summarize empirical and Blom kappa within calibration buckets."""
    sizes = np.asarray(subtree_size, dtype=np.float64)
    empirical = np.asarray(calibration["kappa_emp"], dtype=np.float64)
    reference = np.asarray(calibration["kappa_blom"], dtype=np.float64)
    if not (sizes.shape == empirical.shape == reference.shape):
        raise ValueError(
            f"calibration: expected aligned arrays, got {sizes.shape}, {empirical.shape}, {reference.shape}"
        )
    output = {}
    for lower, upper in buckets:
        mask = (sizes >= lower) & (sizes < upper)
        if int(mask.sum()) < minimum_pairs:
            continue
        output[bucket_label(lower, upper)] = {
            "n_pairs": int(mask.sum()),
            "n_geometric_mean": round(float(np.exp(np.mean(np.log(sizes[mask])))), 6),
            "kappa_emp": round(float(np.mean(empirical[mask])), 6),
            "kappa_emp_sd": round(float(np.std(empirical[mask])), 6),
            "kappa_blom": round(float(np.mean(reference[mask])), 6),
            "empirical_minus_blom": round(float(np.mean(empirical[mask] - reference[mask])), 6),
        }
    return output


def summarize_gap_reference(
    gap: np.ndarray,
    subtree_size: np.ndarray,
    *,
    quantile: float = 0.99,
    buckets: Sequence[tuple[float, float]] = CALIBRATION_BUCKETS,
    minimum_pairs: int = 100,
) -> dict[str, dict[str, float | int]]:
    """Summarize mean and linear-quantile target gaps by calibration bucket."""
    values, sizes = np.asarray(gap, np.float64), np.asarray(subtree_size, np.float64)
    if values.shape != sizes.shape or not values.size:
        raise ValueError(
            f"gap: expected non-empty shape {sizes.shape}, got {values.shape}"
        )
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile: expected value in [0, 1], got {quantile}")
    output = {}
    for lower, upper in buckets:
        mask = (sizes >= lower) & (sizes < upper)
        if int(mask.sum()) < minimum_pairs:
            continue
        selected = values[mask]
        output[bucket_label(lower, upper)] = {
            "n_pairs": int(mask.sum()),
            "n_geometric_mean": round(float(np.exp(np.mean(np.log(sizes[mask])))), 6),
            "mean_gap": round(float(np.mean(selected)), 6),
            "q99_gap": round(float(np.quantile(selected, quantile, method="linear")), 6),
            "gap_sd": round(float(np.std(selected)), 6),
        }
    return output


__all__ = [
    "CALIBRATION_BUCKETS",
    "SIZE_BUCKETS",
    "apply_bucket_constants",
    "bucket_label",
    "fit_bucket_constants",
    "fit_true_blom_calibration",
    "kappa_blom",
    "permute_within_groups",
    "sample_evt_pairs",
    "summarize_calibration",
    "summarize_gap_reference",
]

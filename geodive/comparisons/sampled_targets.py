"""Diagnose sampled subtree-target understatement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geodive.bounds.targets import padded_members, subtree_member_rows
from geodive.comparisons.spec import ComparisonSpec, comparison_output
from geodive.descent import DescentData, load_descent_data
from geodive.protocol import node_root_index, site_kfold
from geodive.records import make_canonical_records, empty_rows


def sampled_target_gaps(
    row_indices: np.ndarray,
    ancestor_indices: np.ndarray,
    query_indices: np.ndarray,
    query_embeddings: np.ndarray,
    node_embeddings: np.ndarray,
    members: Sequence[np.ndarray],
    sampled_members: np.ndarray,
    node_to_sample_row: Mapping[int, int],
) -> np.ndarray:
    """Return full-member maximum minus sampled-member maximum."""
    rows = np.asarray(row_indices, dtype=np.int64)
    gaps = np.empty(len(rows), dtype=np.float32)
    selected_ancestors = ancestor_indices[rows]
    for ancestor in np.unique(selected_ancestors):
        local = np.flatnonzero(selected_ancestors == ancestor)
        source_rows = rows[local]
        full_members = np.asarray(members[int(ancestor)], dtype=np.int64)
        scores = query_embeddings[query_indices[source_rows]] @ node_embeddings[full_members].T
        positions = {int(node): index for index, node in enumerate(full_members)}
        sampled = sampled_members[node_to_sample_row[int(ancestor)]]
        sampled_positions = np.asarray([positions[int(node)] for node in sampled], dtype=np.int64)
        gaps[local] = scores.max(1) - scores[:, sampled_positions].max(1)
    if len(gaps) and gaps.min() < -1e-7:
        raise ValueError(f"gaps: expected non-negative values, got {float(gaps.min())}")
    return np.maximum(gaps, 0.0)


def summarize(gaps: np.ndarray, sizes: np.ndarray, max_descendants: int) -> dict[str, Any]:
    """Summarize all-row and large-subtree understatement."""
    values, subtree = np.asarray(gaps, np.float64), np.asarray(sizes, np.int64)
    if values.ndim != 1 or values.shape != subtree.shape or not len(values):
        raise ValueError(f"inputs: expected aligned non-empty vectors, got {values.shape} and {subtree.shape}")
    large, understated = subtree > int(max_descendants), values > 0.0
    if not large.any():
        raise ValueError("sizes: expected at least one large subtree, got none")
    positive_mean = float(values[understated].mean()) if understated.any() else 0.0
    return {
        "n_rows": len(values),
        "n_large": int(large.sum()),
        "n_understated": int(understated.sum()),
        "share_understated": float(understated.mean()),
        "mean": float(values.mean()),
        "p99": float(np.quantile(values, 0.99)),
        "large_mean": float(values[large].mean()),
        "large_share_understated": float(understated[large].mean()),
        "understated_mean": positive_mean,
        "maximum": float(values.max()),
    }


@dataclass(frozen=True)
class SampledTargetRequest:
    """Hold one cache and sampling protocol."""

    data: DescentData
    parameters: Mapping[str, Any]


def prepare(config: Any) -> SampledTargetRequest:
    """Load the cache for target-sampling diagnosis."""
    return SampledTargetRequest(load_descent_data(config.parameters["cache"]), config.parameters)


def _one_seed(request: SampledTargetRequest, seed: int):
    data, parameters = request.data, request.parameters
    members = subtree_member_rows(data.tree)
    mask = np.ones(len(members), dtype=np.bool_)
    internal, sampled, mapping = padded_members(
        members,
        mask,
        parameters["max_descendants"],
        np.random.default_rng(int(seed)),
    )
    ancestors = np.asarray(data.arrays["anc_idx"], dtype=np.int64)
    if not np.isin(np.unique(ancestors), internal).all():
        raise ValueError("anc_idx: expected internal nodes represented by sampler, got mismatch")
    rows = np.arange(len(ancestors), dtype=np.int64)
    gaps = sampled_target_gaps(
        rows,
        ancestors,
        np.asarray(data.arrays["query_idx"], dtype=np.int64),
        np.asarray(data.arrays["query_emb"], np.float32),
        np.asarray(data.arrays["node_emb"], np.float32),
        members,
        sampled,
        mapping,
    )
    sizes = np.asarray([len(row) for row in members], dtype=np.int64)[ancestors]
    return gaps, sizes


def _cv_cell(request, fold, seed, members, subtree_size):
    data, parameters = request.data, request.parameters
    internal, sampled, mapping = padded_members(
        members,
        fold.split.train_node_mask,
        parameters["max_descendants"],
        np.random.default_rng(int(seed)),
    )
    query_rows = np.asarray(data.arrays["query_idx"], dtype=np.int64)
    ancestors = np.asarray(data.arrays["anc_idx"], dtype=np.int64)
    train = np.zeros(len(data.arrays["query_emb"]), dtype=np.bool_)
    train[fold.split.train_q] = True
    rows = np.flatnonzero(train[query_rows] & np.isin(ancestors, internal))
    gaps = sampled_target_gaps(
        rows,
        ancestors,
        query_rows,
        np.asarray(data.arrays["query_emb"], np.float32),
        np.asarray(data.arrays["node_emb"], np.float32),
        members,
        sampled,
        mapping,
    )
    sizes = subtree_size[ancestors[rows]]
    return gaps, sizes, summarize(gaps, sizes, parameters["max_descendants"])


def _cv_sensitivity(request: SampledTargetRequest):
    data, parameters = request.data, request.parameters
    members = subtree_member_rows(data.tree)
    subtree_size = np.asarray([len(row) for row in members], dtype=np.int64)
    cells, pooled_gaps, pooled_sizes = {}, [], []
    for seed in parameters["sensitivity_seeds"]:
        folds = site_kfold(
            data.tree,
            data.arrays["gt"],
            k=parameters["k"],
            seed=seed,
            val_frac=parameters["val_frac"],
            strict_nodes=True,
        )
        for fold in folds:
            gaps, sizes, summary = _cv_cell(request, fold, seed, members, subtree_size)
            cells[f"s{seed}_f{fold.index}"] = summary
            pooled_gaps.append(gaps)
            pooled_sizes.append(sizes)
    return {
        "per_cell": cells,
        "pooled": summarize(
            np.concatenate(pooled_gaps),
            np.concatenate(pooled_sizes),
            parameters["max_descendants"],
        ),
    }


def evaluate(request: SampledTargetRequest):
    """Evaluate every fixed sampling seed over cached positive rows."""
    parameters, data = request.parameters, request.data
    rows = empty_rows()
    cells = {}
    arms = tuple(f"sample_seed_{seed}" for seed in parameters["sensitivity_seeds"])
    ancestors, queries = np.asarray(data.arrays["anc_idx"]), np.asarray(data.arrays["query_idx"])
    roots = node_root_index(data.tree)
    for arm, seed in enumerate(parameters["sensitivity_seeds"]):
        gaps, sizes = _one_seed(request, int(seed))
        cells[str(seed)] = summarize(gaps, sizes, parameters["max_descendants"])
        for index, gap in enumerate(gaps):
            query, ancestor = int(queries[index]), int(ancestors[index])
            rows["seed"].append(seed)
            rows["fold"].append(-1)
            rows["query"].append(query)
            rows["site"].append(int(roots[ancestor]))
            rows["arm"].append(arm)
            rows["budget_pct"].append(100.0)
            rows["requested_cap"].append(parameters["max_descendants"])
            rows["realized_cap"].append(min(int(sizes[index]), parameters["max_descendants"]))
            rows["reached"].append(int(gap == 0.0))
            rows["rank"].append(1 if gap == 0.0 else 2)
    records = make_canonical_records(arms, rows)
    details = {
        "primary": cells[str(parameters["sampling_seed"])],
        "by_sampling_seed": cells,
        "cv_training_exposure": _cv_sensitivity(request),
        "population": "cached_positive_rows",
    }
    return comparison_output(
        records,
        preset="sampled_target_bias.paper",
        dataset=str(data.metadata.get("dataset", "")),
        k_values=(1,),
        details=details,
    )


PRESETS = (ComparisonSpec("sampled_target_bias.paper", "sampling_seed", "diagnostic", prepare, evaluate),)


__all__ = ["PRESETS", "sampled_target_gaps", "summarize"]

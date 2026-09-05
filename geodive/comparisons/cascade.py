"""Evaluate cached cheap-to-expensive retrieval cascades."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional

from geodive.comparisons.spec import ComparisonOutput, ComparisonSpec, comparison_output
from geodive.descent import DescentData, load_descent_data
from geodive.protocol import site_kfold
from geodive.records import append_visit, make_canonical_records, empty_rows


@dataclass(frozen=True)
class CascadeRequest:
    """Hold aligned cheap embeddings and expensive cache data."""

    data: DescentData
    cheap_gallery: np.ndarray
    cheap_queries: np.ndarray
    parameters: Mapping[str, Any]
    device: str


def prepare(config: Any) -> CascadeRequest:
    """Load and validate cheap embeddings against the expensive cache."""
    parameters = config.parameters
    data = load_descent_data(parameters["cache"])
    cheap = load_descent_data(parameters["cheap_cache"])
    if list(cheap.tree.nodes) != list(data.tree.nodes):
        raise ValueError("cheap_cache.node_ids: expected cache node ids in the same order, got mismatch")
    for field in ("query_ids", "categories"):
        expected, actual = data.metadata.get(field), cheap.metadata.get(field)
        if expected is None or actual is None or actual != expected:
            raise ValueError(f"cheap_cache.{field}: expected matching cache query identities, got mismatch or missing")
    for field in ("gt", "size_fracs"):
        if not np.array_equal(cheap.arrays[field], data.arrays[field]):
            raise ValueError(f"cheap_cache.{field}: expected matching cache query identities, got mismatch")
    gallery = np.asarray(cheap.arrays["node_emb"], dtype=np.float32)
    queries = np.asarray(cheap.arrays["query_emb"], dtype=np.float32)
    return CascadeRequest(data, gallery, queries, parameters, config.device)


def cascade_visits(
    cheap_scores: np.ndarray,
    expensive_scores: np.ndarray,
    shortlist: int,
) -> np.ndarray:
    """Return expensive-score ordering inside each cheap shortlist."""
    cheap, expensive = np.asarray(cheap_scores), np.asarray(expensive_scores)
    if cheap.shape != expensive.shape or cheap.ndim != 2:
        raise ValueError(f"scores: expected aligned [Q,N] matrices, got {cheap.shape} and {expensive.shape}")
    count = min(int(shortlist), cheap.shape[1])
    if count <= 0:
        raise ValueError(f"shortlist: expected positive integer, got {shortlist}")
    partition = np.argpartition(-cheap, count - 1, axis=1)[:, :count]
    output = np.empty_like(partition)
    for row in range(len(cheap)):
        nodes = partition[row]
        order = np.lexsort((nodes, -expensive[row, nodes]))
        output[row] = nodes[order]
    return output


def _score(left: np.ndarray, right: np.ndarray, device: str) -> np.ndarray:
    selected = torch.device(device)
    a = functional.normalize(torch.as_tensor(left, device=selected), dim=-1)
    b = functional.normalize(torch.as_tensor(right, device=selected), dim=-1)
    with torch.no_grad():
        return (a @ b.T).cpu().numpy()


def evaluate(request: CascadeRequest):
    """Emit deterministic outcomes per fold cell for paired downstream comparisons."""
    data, parameters = request.data, request.parameters
    arms = tuple(f"cascade_k{value}" for value in parameters["shortlists"])
    rows, visits = empty_rows(), []
    flops_ratio = float(parameters["cheap_flops"]) / float(parameters["backbone_flops"])
    for seed in parameters["seeds"]:
        folds = site_kfold(
            data.tree,
            data.arrays["gt"],
            k=parameters["k"],
            seed=seed,
            val_frac=parameters["val_frac"],
            strict_nodes=True,
        )
        for fold in folds:
            queries = np.asarray(fold.split.test_q, dtype=np.int64)
            cheap = _score(request.cheap_queries[queries], request.cheap_gallery, request.device)
            expensive = _score(data.arrays["query_emb"][queries], data.arrays["node_emb"], request.device)
            for arm, shortlist in enumerate(parameters["shortlists"]):
                selected = cascade_visits(cheap, expensive, shortlist)
                pct = 100.0 * (flops_ratio + min(shortlist, len(data.tree.nodes)) / len(data.tree.nodes))
                for local, query in enumerate(queries):
                    target = int(data.arrays["gt"][query])
                    append_visit(
                        rows,
                        seed=seed,
                        fold=fold.index,
                        query=int(query),
                        site=int(fold.split.node_root[target]),
                        arm=arm,
                        budget_pct=pct,
                        requested_cap=min(shortlist, len(data.tree.nodes)),
                        visited=selected[local],
                        retrieval=expensive[local],
                        target=target,
                    )
                    visits.append(selected[local])
    records = make_canonical_records(arms, rows, visits)
    details = {
        "cheap": "lores96",
        "flops_ratio": flops_ratio,
        "latency_ratio": float(parameters["latency_ratio"]),
        "cost_formula": "cheap_full_gallery_plus_expensive_shortlist",
    }
    result = comparison_output(
        records,
        preset="cascade.paper",
        dataset=str(data.metadata.get("dataset", "")),
        k_values=parameters["k_values"],
        details=details,
    )
    table = result.summary["metrics"]["table"]
    arm_rows = [
        {"K": int(shortlist), **next(iter(table[arm].values()))}
        for arm, shortlist in zip(arms, parameters["shortlists"])
    ]
    return ComparisonOutput(
        records,
        {**result.summary, "arms": {"lores96": {"rows": arm_rows}}},
        result.artifacts,
    )


PRESETS = (ComparisonSpec("cascade.paper", "fold_seed", "two_stage", prepare, evaluate),)


__all__ = ["PRESETS", "cascade_visits"]

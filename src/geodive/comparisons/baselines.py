"""Provide query-blind subsampling and coarse-level controls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geodive.comparisons.common import (
    ArmSpec, append_visit, canonical_records, comparison_output, empty_rows,
)
from geodive.descent import DescentData, load_descent_data
from geodive.protocol import Fold, site_kfold
from geodive.search import cosine_matrices


@dataclass(frozen=True)
class BaselineRequest:
    """Hold cache-only control inputs."""

    data: DescentData
    parameters: Mapping[str, Any]
    device: str


def _parameters(config: Any) -> Mapping[str, Any]:
    return config.parameters


def prepare(config: Any) -> BaselineRequest:
    """Load the validated cache for both baseline controls."""
    parameters = _parameters(config)
    return BaselineRequest(load_descent_data(parameters["cache"]), parameters, config.run.device)


def stratified_indices(levels: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Allocate a fixed sample proportionally by level using largest remainders."""
    values, sizes = np.unique(levels, return_counts=True)
    exact = sizes * (int(count) / sizes.sum())
    take = np.floor(exact).astype(np.int64)
    for index in np.argsort(-(exact - take))[: int(count) - int(take.sum())]:
        take[index] += 1
    parts = [rng.choice(np.flatnonzero(levels == value), size=int(n), replace=False)
             for value, n in zip(values, take) if n]
    return np.sort(np.concatenate(parts)) if parts else np.empty(0, np.int64)


def ancestor_chains(data: DescentData) -> tuple[np.ndarray, ...]:
    """Return every target's ancestor indices including itself."""
    parent = data.tree.index_view().parent
    chains = []
    for node in range(len(data.tree.nodes)):
        chain, current = [], node
        while current >= 0:
            chain.append(current)
            current = int(parent[current])
        chains.append(np.asarray(chain, dtype=np.int64))
    return tuple(chains)


def subset_ranks(
    cosine: np.ndarray, targets: np.ndarray, selected: np.ndarray,
    chains: Sequence[np.ndarray], miss_rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank exact targets and their best selected ancestors within a subset."""
    positions = {int(node): index for index, node in enumerate(selected)}
    scores = np.asarray(cosine)[:, selected]
    strict = np.full(len(targets), int(miss_rank), dtype=np.int64)
    ancestor = strict.copy()
    for row, target in enumerate(targets):
        position = positions.get(int(target))
        if position is not None:
            strict[row] = 1 + int((scores[row] > scores[row, position]).sum())
        available = [positions[int(node)] for node in chains[int(target)] if int(node) in positions]
        if available:
            ancestor[row] = 1 + int((scores[row] > scores[row, available].max()).sum())
    return strict, ancestor


def _folds(data: DescentData, parameters: Mapping[str, Any]) -> list[Fold]:
    targets = np.asarray(data.arrays["gt"], dtype=np.int64)
    return [fold for seed in parameters["seeds"] for fold in site_kfold(
        data.tree, targets, k=int(parameters["k"]), seed=int(seed),
        val_frac=float(parameters["val_frac"]), strict_nodes=True,
    )]


def _append_subset_rows(
    rows: dict[str, list[Any]], *, data: DescentData, fold: Fold, queries: np.ndarray,
    selected: np.ndarray, cosine: np.ndarray, arm: int, pct: float,
) -> None:
    targets = np.asarray(data.arrays["gt"], dtype=np.int64)
    for local, query in enumerate(queries):
        target = int(targets[query])
        append_visit(
            rows, seed=fold.seed, fold=fold.index, query=int(query),
            site=int(fold.split.node_root[target]), arm=arm, budget_pct=pct,
            requested_cap=len(selected), visited=selected,
            retrieval=cosine[local], target=target,
        )


def _control_details(records, ancestor: Mapping[str, list[np.ndarray]]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, rows in ancestor.items():
        ranks = np.concatenate(rows) if rows else np.empty(0, np.int64)
        values[key] = {f"ancR@{k}": round(100.0 * float((ranks <= k).mean()), 1) for k in (1, 5, 10)}
    values["n_records"] = len(records)
    return values


def evaluate(request: BaselineRequest):
    """Evaluate both control families over the fixed site-fold protocol."""
    data, parameters = request.data, request.parameters
    arms = ("uniform", "coarse_depth")
    rows = empty_rows()
    ancestor: dict[str, list[np.ndarray]] = {}
    chains, view = ancestor_chains(data), data.tree.index_view()
    n_nodes = len(data.tree.nodes)
    for fold in _folds(data, parameters):
        queries = np.asarray(fold.split.test_q, dtype=np.int64)
        cosine = cosine_matrices(data.arrays["query_emb"][queries], data.arrays["node_emb"], device=request.device)
        for pct in parameters["budget_pcts"]:
            count = max(1, min(n_nodes, int(round(float(pct) * n_nodes / 100.0))))
            rng = np.random.default_rng(1000 * fold.seed + int(parameters["draw_seed"]))
            selected = np.sort(rng.choice(n_nodes, size=count, replace=False))
            _, anc = subset_ranks(cosine, data.arrays["gt"][queries], selected, chains, n_nodes + 1)
            ancestor.setdefault(f"uniform@{pct:g}", []).append(anc)
            _append_subset_rows(rows, data=data, fold=fold, queries=queries,
                                selected=selected, cosine=cosine, arm=0, pct=float(pct))
        for level in parameters["depth_levels"]:
            selected = np.flatnonzero(view.depth == level)
            pct = round(100.0 * len(selected) / n_nodes, 2)
            _, anc = subset_ranks(cosine, data.arrays["gt"][queries], selected, chains, n_nodes + 1)
            ancestor.setdefault(f"coarse_depth:{level}", []).append(anc)
            _append_subset_rows(rows, data=data, fold=fold, queries=queries,
                                selected=selected, cosine=cosine, arm=1, pct=pct)
    records = canonical_records(arms, rows)
    return comparison_output(records, preset="baselines.paper", dataset=str(data.metadata.get("dataset", "")),
                             k_values=parameters["k_values"], details=_control_details(records, ancestor))


PRESETS = (ArmSpec("baselines.paper", "subsample_draw", "exact_selected_nodes", prepare, evaluate),)


__all__ = ["PRESETS", "ancestor_chains", "stratified_indices", "subset_ranks"]

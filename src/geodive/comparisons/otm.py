"""Train and evaluate on-policy tree-model comparison presets."""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from geodive.bounds.bundle import HeadBundle, read_head_bundle, restore_head
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.heads import HeadScorer, SizeAwareBound
from geodive.bounds.targets import oracle_priority, subtree_member_rows
from geodive.comparisons.common import (
    ArmSpec, append_visit, canonical_records, comparison_output, empty_rows,
)
from geodive.descent import DescentData, load_descent_data
from geodive.protocol import Fold, site_kfold
from geodive.search import bestfirst_order, cosine_matrices
from geodive.tree import subtree_sizes


@dataclass(frozen=True)
class OnPolicyBatch:
    """Store one frozen round of nested best-first trajectories."""

    query_idx: np.ndarray
    nodes: np.ndarray
    targets: np.ndarray
    position_weight: np.ndarray
    budgets: tuple[int, ...]

    @property
    def n_pairs(self) -> int:
        """Return the dense query-position pair count."""
        return int(self.nodes.size)


@dataclass(frozen=True)
class OTMRequest:
    """Hold one resolved OTM protocol."""

    data: DescentData
    bundle: HeadBundle | None
    parameters: Mapping[str, Any]
    device: str
    preset: str
    timed: bool


def prepare(config: Any) -> OTMRequest:
    """Load the cache and optional warm-start bundle."""
    parameters = config.parameters
    data = load_descent_data(parameters["cache"])
    source = str(parameters["baseline_head_bundle"])
    bundle = None if not source else read_head_bundle(
        source, expected_nodes=len(data.tree.nodes), expected_queries=len(data.arrays["query_emb"]),
    )
    return OTMRequest(data, bundle, parameters, config.run.device, config.preset, config.timed)


def mine_onpolicy_from_matrices(
    query_idx: Sequence[int], priority: np.ndarray, retrieval: np.ndarray,
    roots: Sequence[int], children: Sequence[Sequence[int]], budgets: Sequence[int],
) -> OnPolicyBatch:
    """Mine exact subtree targets on nested frozen-policy trajectories."""
    qidx = np.asarray(query_idx, dtype=np.int64)
    priority, retrieval = np.asarray(priority, np.float32), np.asarray(retrieval, np.float32)
    budget_values = tuple(sorted(set(int(value) for value in budgets)))
    if priority.shape != retrieval.shape or priority.shape[0] != len(qidx):
        raise ValueError(f"matrices: expected aligned [Q, N] values for {len(qidx)} queries, got {priority.shape} and {retrieval.shape}")
    if not budget_values or budget_values[0] <= 0:
        raise ValueError(f"budgets: expected positive values, got {budget_values}")
    maximum = budget_values[-1]
    nodes = np.empty((len(qidx), maximum), dtype=np.int32)
    target = _subtree_max(retrieval, children)
    targets = np.empty((len(qidx), maximum), dtype=np.float32)
    for row in range(len(qidx)):
        visit = bestfirst_order(roots, children, priority[row], maximum)
        if len(visit) != maximum:
            raise ValueError(f"trajectory: expected {maximum} visits, got {len(visit)}")
        nodes[row], targets[row] = visit, target[row, visit]
    positions = np.arange(maximum)
    weight = np.asarray([sum(position < value for value in budget_values) for position in positions], np.float32)
    return OnPolicyBatch(qidx, nodes, targets, weight, budget_values)


def _subtree_max(retrieval: np.ndarray, children: Sequence[Sequence[int]]) -> np.ndarray:
    values = np.asarray(retrieval, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(children):
        raise ValueError(f"retrieval: expected [Q, {len(children)}], got {values.shape}")
    parent = np.full(len(children), -1, dtype=np.int64)
    for node, child_values in enumerate(children):
        for child in child_values:
            if parent[int(child)] >= 0:
                raise ValueError(f"children: expected forest, got duplicate parent for {child}")
            parent[int(child)] = node
    depth = np.zeros(len(children), dtype=np.int64)
    for node in range(len(children)):
        current = node
        while parent[current] >= 0:
            depth[node] += 1
            current = int(parent[current])
    output = values.copy()
    for child in np.argsort(-depth, kind="stable"):
        node = int(parent[child])
        if node >= 0:
            output[:, node] = np.maximum(output[:, node], output[:, child])
    return output


def train_onpolicy(
    module: torch.nn.Module, node_emb: np.ndarray, query_emb: np.ndarray,
    visits: OnPolicyBatch, *, node_sizes: np.ndarray, node_zoom: np.ndarray,
    epochs: int, learning_rate: float, batch_pairs: int, quantile: float,
    device: str, seed: int,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Update a warm head on trajectory-count-weighted exact targets."""
    torch.manual_seed(int(seed))
    rng, selected_device = np.random.default_rng(int(seed)), torch.device(device)
    nodes = torch.as_tensor(np.asarray(node_emb, np.float32), device=selected_device)
    queries = torch.as_tensor(np.asarray(query_emb, np.float32), device=selected_device)
    sizes = torch.as_tensor(np.asarray(node_sizes, np.float32), device=selected_device)
    zoom = torch.as_tensor(np.asarray(node_zoom, np.float32), device=selected_device)
    module = module.to(selected_device).train()
    optimizer = torch.optim.Adam(module.parameters(), lr=float(learning_rate))
    probability = np.asarray(visits.position_weight, dtype=np.float64)
    probability /= probability.sum()
    first, final = None, 0.0
    for _ in range(int(epochs)):
        query_row = rng.integers(0, len(visits.query_idx), int(batch_pairs))
        position = rng.choice(visits.nodes.shape[1], int(batch_pairs), p=probability)
        query_id = torch.as_tensor(visits.query_idx[query_row], device=selected_device)
        node_id = torch.as_tensor(visits.nodes[query_row, position].astype(np.int64), device=selected_device)
        target = torch.as_tensor(visits.targets[query_row, position], device=selected_device)
        bound = _aligned_bound(module, queries[query_id], nodes[node_id], sizes[node_id], zoom[node_id])
        residual = target - bound
        loss = (float(quantile) * torch.relu(residual) + (1.0 - float(quantile)) * torch.relu(-residual)).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        final = float(loss.detach().cpu())
        first = final if first is None else first
    module.eval()
    return module, {"loss_first": float(first), "loss": final, "n_pairs": visits.n_pairs,
                    "n_queries": len(visits.query_idx), "weighting": "trajectory_count"}


def _aligned_bound(module, queries, nodes, sizes, zoom):
    if isinstance(module, SizeAwareBound):
        return module.sim_upper(queries, nodes, sizes, zoom)
    return module.sim_upper(queries, nodes)


def _warm_arm(preset: str) -> str:
    return "sizeaware" if preset == "otm.image_sizeaware_control" else "direct_pinball"


def _training_rows(data: DescentData, fold: Fold) -> dict[str, np.ndarray]:
    query_mask = np.zeros(len(data.arrays["query_emb"]), dtype=np.bool_)
    query_mask[fold.split.train_q] = True
    keep = query_mask[np.asarray(data.arrays["query_idx"], dtype=np.int64)]
    return {key: np.asarray(data.arrays[key])[keep]
            for key in ("anc_idx", "gap", "query_idx", "target_score", "dzoom")}


def _warm_module(request: OTMRequest, fold: Fold, arm: str, members):
    if request.bundle is not None:
        return restore_head(request.bundle.select(arm, fold.seed, fold.index), device=request.device), {"loaded": True}
    parameters = request.parameters
    options = FitOptions(
        epochs=int(parameters["epochs"]), learning_rate=float(parameters["learning_rate"]),
        batch_pairs=int(parameters["batch_pairs"]), max_descendants=int(parameters["max_descendants"]),
        quantile=float(parameters["quantile"]),
    )
    return fit_head(
        arm, request.data.arrays["node_emb"], request.data.arrays["query_emb"],
        _training_rows(request.data, fold), fold.split.train_node_mask, members,
        base_seed=fold.seed, fold=fold.index, tree=request.data.tree,
        node_zoom=request.data.tree.index_view().zoom.astype(np.float32),
        options=options, device=request.device,
    )


def _score(module, request: OTMRequest, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    data, start = request.data, time.perf_counter()
    scorer = HeadScorer(
        module, data.arrays["node_emb"], subtree_size=subtree_sizes(data.tree).astype(np.float32),
        node_zoom=data.tree.index_view().zoom.astype(np.float32), device=request.device, optimized=True,
    )
    priority, _ = scorer.matrices(data.arrays["query_emb"][queries])
    elapsed = time.perf_counter() - start
    cosine = cosine_matrices(data.arrays["query_emb"][queries], data.arrays["node_emb"], device=request.device)
    return np.asarray(priority, np.float32), cosine, elapsed


def _limits(values: np.ndarray, limit: int | None) -> np.ndarray:
    array = np.asarray(values, dtype=np.int64)
    return array if limit is None else array[: int(limit)]


def _evaluate_arm(rows, visits, request, fold, queries, module, arm_index, pcts, timings):
    priority, cosine, scorer_seconds = _score(module, request, queries)
    roots, children = request.data.tree.index_view().roots, request.data.tree.index_view().children
    targets, n_nodes = np.asarray(request.data.arrays["gt"]), len(request.data.tree.nodes)
    for local, query in enumerate(queries):
        start = time.perf_counter()
        caps = _budgets(n_nodes, pcts, len(roots))
        order = bestfirst_order(roots, children, priority[local], max(caps))
        selection_seconds = time.perf_counter() - start
        target = int(targets[query]); site = int(fold.split.node_root[target])
        for pct, cap in zip(pcts, caps):
            visit = order[:cap]
            append_visit(rows, seed=fold.seed, fold=fold.index, query=int(query), site=site,
                         arm=arm_index, budget_pct=100.0 * cap / n_nodes, requested_cap=cap,
                         visited=visit, retrieval=cosine[local], target=target)
            visits.append(visit)
            if request.timed:
                timings["scorer_seconds"].append(scorer_seconds / max(len(queries), 1))
                timings["selection_seconds"].append(selection_seconds)


def _budgets(n_nodes: int, fractions: Sequence[float], n_roots: int) -> tuple[int, ...]:
    return tuple(min(n_nodes, max(n_roots + 1, int(float(value) * n_nodes))) for value in fractions)


def _training_forest(data: DescentData, fold: Fold):
    mask, view = np.asarray(fold.split.train_node_mask, dtype=np.bool_), data.tree.index_view()
    roots = [int(root) for root in view.roots if mask[int(root)]]
    children = [np.asarray([child for child in row if mask[int(child)]], dtype=np.int64)
                if mask[node] else np.empty(0, dtype=np.int64)
                for node, row in enumerate(view.children)]
    return roots, children, int(mask.sum())


def _run_fold(request, fold, rows, visits, arms, members, fit, checkpoints, timings):
    parameters, data = request.parameters, request.data
    train_q = _limits(fold.split.train_q, parameters["query_limit"])
    test_q = _limits(fold.split.test_q, parameters["query_limit"])
    warm_arm = _warm_arm(request.preset)
    module, warm_fit = _warm_module(request, fold, warm_arm, members)
    fit.setdefault("otm_r0", []).append({"seed": fold.seed, "fold": fold.index, **warm_fit})
    pcts = parameters["budget_fracs"]
    _evaluate_arm(rows, visits, request, fold, test_q, module, 0, pcts, timings)
    train_roots, train_children, n_train = _training_forest(data, fold)
    budgets = _budgets(n_train, pcts, len(train_roots))
    for round_index in range(1, int(parameters["rounds"]) + 1):
        priority, cosine, _ = _score(module, request, train_q)
        batch = mine_onpolicy_from_matrices(
            train_q, priority, cosine, train_roots, train_children, budgets,
        )
        module, metrics = train_onpolicy(
            module, data.arrays["node_emb"], data.arrays["query_emb"], batch,
            node_sizes=subtree_sizes(data.tree), node_zoom=data.tree.index_view().zoom,
            epochs=parameters["onpolicy_epochs"], learning_rate=parameters["learning_rate"],
            batch_pairs=parameters["batch_pairs"], quantile=parameters["quantile"],
            device=request.device, seed=fold.seed * 1000 + fold.index + round_index,
        )
        arm = f"otm_r{round_index}"
        fit.setdefault(arm, []).append({"seed": fold.seed, "fold": fold.index, **metrics})
        _evaluate_arm(rows, visits, request, fold, test_q, module, arms.index(arm), pcts, timings)
    checkpoints[f"s{fold.seed}f{fold.index}"] = {
        "architecture": warm_arm, "hparams": dict(module.hparams),
        "state_dict": {key: value.detach().cpu() for key, value in module.state_dict().items()},
        "train_q": train_q, "test_q": test_q,
    }


def evaluate(request: OTMRequest):
    """Run warm-start and updating on-policy rounds over all configured cells."""
    parameters, data = request.parameters, request.data
    arms = tuple(f"otm_r{index}" for index in range(int(parameters["rounds"]) + 1))
    rows, visits, fit, checkpoints = empty_rows(), [], {}, {}
    timings = {"scorer_seconds": [], "selection_seconds": []}
    if request.timed:
        rows.update(timings)
    members = subtree_member_rows(data.tree)
    for seed in parameters["seeds"]:
        for fold in site_kfold(data.tree, data.arrays["gt"], k=parameters["k"], seed=seed,
                               val_frac=parameters["val_frac"], strict_nodes=True):
            _run_fold(request, fold, rows, visits, arms, members, fit, checkpoints, timings)
    records = canonical_records(arms, rows, visits)
    details = {"rounds": parameters["rounds"], "mining_policy": "updating",
               "target": "exact_subtree_max", "timed": request.timed,
               "timing_identity_columns": list(empty_rows())}
    artifacts = {"checkpoint": ("torch", {"schema_version": 1, "cells": checkpoints})}
    return comparison_output(records, preset=request.preset, dataset=str(data.metadata.get("dataset", "")),
                             k_values=parameters["k_values"], fit=fit, details=details, artifacts=artifacts)


PRESETS = tuple(
    ArmSpec(name, "fit_seed", "exact_cap", prepare, evaluate)
    for name in ("otm.image_fullgrid", "otm.image_sizeaware_control", "otm.text_s74")
)


__all__ = ["OnPolicyBatch", "PRESETS", "mine_onpolicy_from_matrices", "train_onpolicy"]

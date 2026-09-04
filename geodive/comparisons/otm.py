"""Train and evaluate on-policy tree-model comparison presets."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from geodive.bounds.bundle import HeadBundle, read_head_bundle, restore_head
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.heads import SizeAwareBound
from geodive.bounds.targets import subtree_member_rows
from geodive.comparisons.spec import ComparisonSpec, comparison_output
from geodive.descent import DescentData, load_descent_data
from geodive.protocol import Fold, site_kfold
from geodive.records import append_visit, make_canonical_records, empty_rows
from geodive.descent.search import bestfirst_order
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
    bundle = (
        None
        if not source
        else read_head_bundle(
            source,
            expected_nodes=len(data.tree.nodes),
            expected_queries=len(data.arrays["query_emb"]),
        )
    )
    if bundle is not None and bundle.cache_identity.get("identity") != data.identity:
        raise ValueError(
            f"baseline_head_bundle.cache_identity: expected {data.identity}, "
            f"got {bundle.cache_identity.get('identity')}"
        )
    return OTMRequest(data, bundle, parameters, config.device, config.preset, config.timed)


def mine_onpolicy_from_matrices(
    query_idx: Sequence[int],
    priority: np.ndarray,
    retrieval: np.ndarray,
    roots: Sequence[int],
    children: Sequence[Sequence[int]],
    budgets: Sequence[int],
) -> OnPolicyBatch:
    """Mine exact subtree targets on nested frozen-policy trajectories."""
    qidx = np.asarray(query_idx, dtype=np.int64)
    priority, retrieval = np.asarray(priority, np.float32), np.asarray(retrieval, np.float32)
    budget_values = tuple(sorted(set(int(value) for value in budgets)))
    if priority.shape != retrieval.shape or priority.shape[0] != len(qidx):
        raise ValueError(
            f"matrices: expected aligned [Q, N] values for {len(qidx)} queries, "
            f"got {priority.shape} and {retrieval.shape}"
        )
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
    module: torch.nn.Module,
    node_emb: np.ndarray,
    query_emb: np.ndarray,
    visits: OnPolicyBatch,
    *,
    node_sizes: np.ndarray,
    node_zoom: np.ndarray,
    epochs: int,
    learning_rate: float,
    batch_pairs: int,
    quantile: float,
    device: str,
    seed: int,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Update a warm head on trajectory-count-weighted exact targets."""
    if int(epochs) <= 0:
        raise ValueError(f"epochs: expected positive integer, got {epochs}")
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
    first, final, mean_gap, valid = None, 0.0, 0.0, 0.0
    for _ in range(int(epochs)):
        query_row = rng.integers(0, len(visits.query_idx), int(batch_pairs))
        position = rng.choice(visits.nodes.shape[1], int(batch_pairs), p=probability)
        query_id = torch.as_tensor(visits.query_idx[query_row], device=selected_device)
        node_id = torch.as_tensor(visits.nodes[query_row, position].astype(np.int64), device=selected_device)
        target = torch.as_tensor(visits.targets[query_row, position], device=selected_device)
        bound = _aligned_bound(module, queries[query_id], nodes[node_id], sizes[node_id], zoom[node_id])
        residual = target - bound
        loss = (float(quantile) * torch.relu(residual) + (1.0 - float(quantile)) * torch.relu(-residual)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final = float(loss.detach().cpu())
        mean_gap = float((target - (queries[query_id] * nodes[node_id]).sum(-1)).mean().cpu())
        valid = float((bound >= target).float().mean().detach().cpu())
        first = final if first is None else first
    module.eval()
    return module, {
        "loss": final,
        "mean_target_gap": mean_gap,
        "valid_pct": valid,
        "loss_first": float(first),
        "n_queries": len(visits.query_idx),
        "n_pairs": visits.n_pairs,
        "weighted_pairs": float(len(visits.query_idx) * visits.position_weight.sum()),
        "weighting_scheme": "traj_count",
        "support_mix_ratio": 0.0,
        "replay_pairs": 0,
    }


def _aligned_bound(module, queries, nodes, sizes, zoom):
    if isinstance(module, SizeAwareBound):
        return module.sim_upper(queries, nodes, sizes, zoom)
    return module.sim_upper(queries, nodes)


def _warm_arm(preset: str) -> str:
    if preset == "otm.image_sizeaware_control":
        return "sizeaware"
    if preset in {"otm.image_fullgrid", "otm.text_s74"}:
        return "direct_pinball"
    raise ValueError(f"preset: expected OTM preset, got {preset}")


def _training_rows(data: DescentData, fold: Fold) -> dict[str, np.ndarray]:
    query_mask = np.zeros(len(data.arrays["query_emb"]), dtype=np.bool_)
    query_mask[fold.split.train_q] = True
    keep = query_mask[np.asarray(data.arrays["query_idx"], dtype=np.int64)]
    return {key: np.asarray(data.arrays[key])[keep] for key in ("anc_idx", "gap", "query_idx", "target_score", "dzoom")}


def _warm_module(request: OTMRequest, fold: Fold, arm: str, members):
    if request.bundle is not None:
        record = request.bundle.select(arm, fold.seed, fold.index)
        for name in ("train_q", "val_q", "test_q"):
            actual = np.asarray(getattr(record, name), dtype=np.int64)
            expected = np.asarray(getattr(fold.split, name), dtype=np.int64)
            if not np.array_equal(actual, expected):
                raise ValueError(f"head.{name}: expected fold {fold.index} partition, got mismatch")
        return restore_head(record, device=request.device), {"loaded": True}
    parameters = request.parameters
    options = FitOptions(
        epochs=int(parameters["epochs"]),
        learning_rate=float(parameters["learning_rate"]),
        batch_pairs=int(parameters["batch_pairs"]),
        max_descendants=int(parameters["max_descendants"]),
        quantile=float(parameters["quantile"]),
        seed_override=fold.seed,
    )
    return fit_head(
        arm,
        request.data.arrays["node_emb"],
        request.data.arrays["query_emb"],
        _training_rows(request.data, fold),
        fold.split.train_node_mask,
        members,
        base_seed=fold.seed,
        fold=fold.index,
        tree=request.data.tree,
        node_zoom=request.data.tree.index_view().zoom.astype(np.float32),
        options=options,
        device=request.device,
    )


def _score(module, request: OTMRequest, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    data, selected = request.data, torch.device(request.device)
    node = torch.as_tensor(np.asarray(data.arrays["node_emb"], np.float32), device=selected)
    query = torch.as_tensor(np.asarray(data.arrays["query_emb"][queries], np.float32), device=selected)
    size = torch.as_tensor(subtree_sizes(data.tree).astype(np.float32), device=selected)
    module = module.eval().to(selected)
    with torch.no_grad():
        cosine = (query @ node.T).cpu().numpy()
        start = time.perf_counter()
        priority = np.empty((len(query), len(node)), dtype=np.float32)
        for row in range(len(query)):
            if isinstance(module, SizeAwareBound):
                value = module.bound_all(query[row], node, size)
            else:
                expanded = query[row].unsqueeze(0).expand(len(node), -1)
                residual = module.sp(module.head(torch.cat([expanded, node], -1))).squeeze(-1)
                value = node @ query[row] + residual
            priority[row] = value.cpu().numpy()
        elapsed = time.perf_counter() - start
    return priority, np.asarray(cosine, np.float32), elapsed


def _evaluate_batch(rows, visits, request, fold, queries, module, arm_index, fractions, timings):
    priority, cosine, scorer_seconds = _score(module, request, queries)
    roots, children = request.data.tree.index_view().roots, request.data.tree.index_view().children
    targets, n_nodes = np.asarray(request.data.arrays["gt"]), len(request.data.tree.nodes)
    for local, query in enumerate(queries):
        caps = _budgets(n_nodes, fractions, len(roots))
        target = int(targets[query])
        site = int(fold.split.node_root[target])
        for fraction, cap in zip(fractions, caps):
            start = time.perf_counter()
            visit = bestfirst_order(roots, children, priority[local], cap)
            selection_seconds = time.perf_counter() - start
            append_visit(
                rows,
                seed=fold.seed,
                fold=fold.index,
                query=int(query),
                site=site,
                arm=arm_index,
                budget_pct=round(100.0 * cap / n_nodes, 1),
                requested_cap=cap,
                visited=visit,
                retrieval=cosine[local],
                target=target,
            )
            visits.append(visit)
            if request.timed:
                timings["scorer_seconds"].append(scorer_seconds / max(len(queries), 1))
                timings["selection_seconds"].append(selection_seconds)


def _evaluate_arm(rows, visits, request, fold, queries, module, arm_index, fractions, timings):
    step = int(request.parameters["query_batch"])
    if step <= 0:
        raise ValueError(f"query_batch: expected positive integer, got {step}")
    for start in range(0, len(queries), step):
        current = queries[start : start + step]
        _evaluate_batch(
            rows,
            visits,
            request,
            fold,
            current,
            module,
            arm_index,
            fractions,
            timings,
        )


def _budgets(n_nodes: int, fractions: Sequence[float], n_roots: int) -> tuple[int, ...]:
    return tuple(min(n_nodes, max(n_roots + 1, int(float(value) * n_nodes))) for value in fractions)


def _training_forest(data: DescentData, fold: Fold):
    mask, view = np.asarray(fold.split.train_node_mask, dtype=np.bool_), data.tree.index_view()
    roots = [int(root) for root in view.roots if mask[int(root)]]
    children = [
        np.asarray([child for child in row if mask[int(child)]], dtype=np.int64)
        if mask[node]
        else np.empty(0, dtype=np.int64)
        for node, row in enumerate(view.children)
    ]
    return roots, children, int(mask.sum())


def _mine_onpolicy(request, module, queries, roots, children, budgets):
    qidx, maximum = np.asarray(queries, dtype=np.int64), max(budgets)
    nodes = np.empty((len(qidx), maximum), dtype=np.int32)
    targets = np.empty((len(qidx), maximum), dtype=np.float32)
    weight = None
    step = int(request.parameters["query_batch"])
    if step <= 0:
        raise ValueError(f"query_batch: expected positive integer, got {step}")
    for start in range(0, len(qidx), step):
        stop, current = min(start + step, len(qidx)), qidx[start : start + step]
        priority, cosine, _ = _score(module, request, current)
        mined = mine_onpolicy_from_matrices(
            current,
            priority,
            cosine,
            roots,
            children,
            budgets,
        )
        nodes[start:stop], targets[start:stop] = mined.nodes, mined.targets
        weight = mined.position_weight
    if weight is None:
        raise ValueError("queries: expected non-empty on-policy split, got empty")
    return OnPolicyBatch(qidx, nodes, targets, weight, tuple(budgets))


def _update_seed(fold: Fold, round_index: int) -> int:
    return int(fold.seed) * 1000 + int(fold.index) * 100 + int(round_index)


def _support_stats(batch: OnPolicyBatch, children, n_train: int) -> dict[str, float | int]:
    unique = int(np.unique(batch.nodes).size)
    leaf = np.asarray([not len(row) for row in children], dtype=np.float32)
    return {
        "support_unique_nodes": unique,
        "support_unique_node_pct": 100.0 * unique / max(int(n_train), 1),
        "support_leaf_pair_pct": 100.0 * float(leaf[batch.nodes].mean()),
    }


def _support_jaccard(left: OnPolicyBatch, right: OnPolicyBatch) -> float:
    if not np.array_equal(left.query_idx, right.query_idx):
        raise ValueError("query_idx: expected matching on-policy rows, got different values")
    overlap = []
    for first, second in zip(left.nodes, right.nodes):
        first_set, second_set = set(map(int, first)), set(map(int, second))
        overlap.append(len(first_set & second_set) / len(first_set | second_set))
    return float(np.mean(overlap))


def _run_fold(request, fold, rows, visits, arms, members, fit, checkpoints, timings):
    parameters, data = request.parameters, request.data
    train_q = np.asarray(fold.split.train_q, dtype=np.int64)
    test_q = np.asarray(fold.split.test_q, dtype=np.int64)
    if parameters["query_limit"] is not None:
        train_q = train_q[: int(parameters["query_limit"])]
        test_q = test_q[: int(parameters["query_limit"])]
    warm_arm = _warm_arm(request.preset)
    module, warm_fit = _warm_module(request, fold, warm_arm, members)
    fit.setdefault("otm_r0", []).append({"seed": fold.seed, "fold": fold.index, **warm_fit})
    fractions = parameters["budget_fracs"]
    _evaluate_arm(rows, visits, request, fold, test_q, module, 0, fractions, timings)
    train_roots, train_children, n_train = _training_forest(data, fold)
    budgets = _budgets(n_train, fractions, len(train_roots))
    prior_batch = None
    for round_index in range(1, int(parameters["rounds"]) + 1):
        batch = _mine_onpolicy(
            request,
            module,
            train_q,
            train_roots,
            train_children,
            budgets,
        )
        module, metrics = train_onpolicy(
            module,
            data.arrays["node_emb"],
            data.arrays["query_emb"],
            batch,
            node_sizes=subtree_sizes(data.tree),
            node_zoom=data.tree.index_view().zoom,
            epochs=parameters["onpolicy_epochs"],
            learning_rate=parameters["learning_rate"],
            batch_pairs=parameters["batch_pairs"],
            quantile=parameters["quantile"],
            device=request.device,
            seed=_update_seed(fold, round_index),
        )
        metrics.update(_support_stats(batch, train_children, n_train))
        if prior_batch is not None:
            metrics["support_jaccard_prev"] = _support_jaccard(prior_batch, batch)
        if round_index == 1 and "loss" in warm_fit:
            metrics.update({"warm_loss": warm_fit["loss"], "warm_valid_pct": warm_fit["valid_pct"]})
        arm = f"otm_r{round_index}"
        fit.setdefault(arm, []).append({"seed": fold.seed, "fold": fold.index, **metrics})
        _evaluate_arm(
            rows,
            visits,
            request,
            fold,
            test_q,
            module,
            arms.index(arm),
            fractions,
            timings,
        )
        prior_batch = batch
    checkpoints[f"s{fold.seed}f{fold.index}"] = {
        "architecture": warm_arm,
        "hparams": dict(module.hparams),
        "state_dict": {key: value.detach().cpu() for key, value in module.state_dict().items()},
        "train_q": train_q,
        "test_q": test_q,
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
        for fold in site_kfold(
            data.tree,
            data.arrays["gt"],
            k=parameters["k"],
            seed=seed,
            val_frac=parameters["val_frac"],
            strict_nodes=True,
        ):
            _run_fold(request, fold, rows, visits, arms, members, fit, checkpoints, timings)
    records = make_canonical_records(arms, rows, visits)
    details = {
        "rounds": parameters["rounds"],
        "mining_policy": "updating",
        "target": "exact_subtree_max",
        "fit_seed": "outer",
        "update_seed": "outer_fold_round",
        "timed": request.timed,
        "timing_identity_columns": list(empty_rows()),
    }
    artifacts = {"checkpoint": ("torch", {"schema_version": 1, "cells": checkpoints})}
    return comparison_output(
        records,
        preset=request.preset,
        dataset=str(data.metadata.get("dataset", "")),
        k_values=parameters["k_values"],
        fit=fit,
        details=details,
        artifacts=artifacts,
    )


PRESETS = tuple(
    ComparisonSpec(name, "fit_seed", "exact_cap", prepare, evaluate)
    for name in ("otm.image_fullgrid", "otm.image_sizeaware_control", "otm.text_s74")
)


__all__ = ["OnPolicyBatch", "PRESETS", "mine_onpolicy_from_matrices", "train_onpolicy"]

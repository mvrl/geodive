"""Evaluate registered traversal mechanisms and admissibility diagnostics."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from geodive.bounds.bundle import HeadBundle, HeadRecord, make_head_record, read_head_bundle, restore_head
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.heads import HeadScorer
from geodive.bounds.targets import oracle_priority, subtree_member_rows
from geodive.comparisons.spec import ComparisonSpec, comparison_output
from geodive.descent import DescentData, load_descent_data
from geodive.protocol import Fold, site_kfold
from geodive.records import append_visit, make_canonical_records, empty_rows
from geodive.descent.search import (
    AttentionSamplingSearch,
    GreedyPathSearch,
    LevelSyncTopKSearch,
    ZoomSearchTransplantSearch,
    beam_order,
    bestfirst_order,
    cosine_matrices,
)
from geodive.tree import subtree_sizes


@dataclass(frozen=True)
class MechanismRequest:
    """Hold mechanism inputs and fixed protocol values."""

    data: DescentData
    bundle: HeadBundle | None
    parameters: Mapping[str, Any]
    device: str
    preset: str


def prepare(config: Any) -> MechanismRequest:
    """Load the cache and optional size-aware head bundle."""
    parameters = config.parameters
    data = load_descent_data(parameters["cache"])
    source = str(parameters["head_bundle"])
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
            f"head_bundle.cache_identity: expected {data.identity}, got {bundle.cache_identity.get('identity')}"
        )
    return MechanismRequest(data, bundle, parameters, config.device, config.preset)


def _train_rows(data: DescentData, fold: Fold) -> dict[str, np.ndarray]:
    train = np.zeros(len(data.arrays["query_emb"]), dtype=np.bool_)
    train[np.asarray(fold.split.train_q, dtype=np.int64)] = True
    take = train[np.asarray(data.arrays["query_idx"], dtype=np.int64)]
    return {key: np.asarray(data.arrays[key])[take] for key in ("anc_idx", "gap", "query_idx", "target_score", "dzoom")}


def _head(
    arm: str,
    request: MechanismRequest,
    fold: Fold,
    members: Sequence[np.ndarray],
) -> tuple[Any, HeadRecord]:
    data, parameters = request.data, request.parameters
    if request.bundle is not None and arm not in request.bundle.head_specs:
        raise ValueError(f"head_bundle.head_specs: expected {arm!r}, got {sorted(request.bundle.head_specs)}")
    if request.bundle is not None:
        record = request.bundle.select(arm, fold.seed, fold.index)
        for name in ("train_q", "val_q", "test_q"):
            actual = np.asarray(getattr(record, name), dtype=np.int64)
            expected = np.asarray(getattr(fold.split, name), dtype=np.int64)
            if not np.array_equal(actual, expected):
                raise ValueError(f"head.{name}: expected fold {fold.index} partition, got mismatch")
        return restore_head(record, device=request.device), record
    options = FitOptions(epochs=int(parameters["epochs"]))
    module, metrics = fit_head(
        arm,
        data.arrays["node_emb"],
        data.arrays["query_emb"],
        _train_rows(data, fold),
        fold.split.train_node_mask,
        members,
        base_seed=fold.seed,
        fold=fold.index,
        tree=data.tree,
        node_zoom=data.tree.index_view().zoom.astype(np.float32),
        options=options,
        device=request.device,
    )
    record = make_head_record(
        arm,
        fold.seed,
        fold.index,
        module,
        train_q=fold.split.train_q,
        val_q=fold.split.val_q,
        test_q=fold.split.test_q,
        fit_metrics=metrics,
    )
    return module, record


def _matrix(module: Any, request: MechanismRequest, queries: np.ndarray) -> np.ndarray:
    data = request.data
    scorer = HeadScorer(
        module,
        data.arrays["node_emb"],
        subtree_size=subtree_sizes(data.tree).astype(np.float32),
        node_zoom=data.tree.index_view().zoom.astype(np.float32),
        device=request.device,
        optimized=False,
    )
    priority, _ = scorer.matrices(data.arrays["query_emb"][queries])
    return np.asarray(priority, dtype=np.float32)


def _attention_sampling(parameters, seed, query_id, selected):
    draw_seed = int(seed) * 10_000_019 + int(query_id)
    return AttentionSamplingSearch(
        parameters["attention_temperature"],
        parameters["attention_level"],
        draw_seed,
    )


def _greedy_path(parameters, seed, query_id, selected):
    return GreedyPathSearch()


def _levelsync_topk(parameters, seed, query_id, selected):
    return LevelSyncTopKSearch(int(parameters["levelsync_topk"]))


def _zoomsearch(parameters, seed, query_id, selected):
    if selected is None:
        raise ValueError("zoomsearch parameters: expected validation selection, got missing")
    threshold, bias = selected["threshold"], selected["depth_bias"]
    return ZoomSearchTransplantSearch(threshold, bias, parameters["zoom_max_branches"])


MECHANISM_SELECTORS: Mapping[str, Callable[..., Any]] = MappingProxyType(
    {
        "attention_sampling": _attention_sampling,
        "greedy_path": _greedy_path,
        "levelsync_topk": _levelsync_topk,
        "zoomsearch": _zoomsearch,
    }
)


def _search_visit(
    name: str,
    priority: np.ndarray,
    cosine: np.ndarray,
    request: MechanismRequest,
    cap: int,
    query_id: int,
    seed: int,
    parameters: Mapping[str, Any],
    selected: Mapping[str, float] | None = None,
) -> list[int]:
    factory = MECHANISM_SELECTORS.get(name)
    if factory is None:
        raise ValueError(f"mechanism: expected registered name, got {name}")
    tree, roots = request.data.tree, request.data.tree.natural_roots()
    strategy = factory(parameters, seed, query_id, selected)
    stable_ids = [0] if name == "attention_sampling" else [query_id]
    result = strategy.search(priority[None], cosine[None], tree, roots, k=10, budget=cap, query_ids=stable_ids)
    return result.visits[0].tolist()


def _append_pair(
    rows,
    visits,
    *,
    request,
    fold,
    query,
    pct,
    cap,
    mechanism,
    priority,
    cosine,
    arm_ids,
    parameters,
    selected,
) -> None:
    target = int(request.data.arrays["gt"][query])
    site = int(fold.split.node_root[target])
    visit = _search_visit(
        mechanism,
        priority,
        cosine,
        request,
        cap,
        query,
        fold.seed,
        parameters,
        selected,
    )
    reference = bestfirst_order(
        request.data.tree.index_view().roots,
        request.data.tree.index_view().children,
        priority,
        len(visit),
    )
    for arm, selected in ((mechanism, visit), (f"{mechanism}_bestfirst", reference)):
        append_visit(
            rows,
            seed=fold.seed,
            fold=fold.index,
            query=query,
            site=site,
            arm=arm_ids[arm],
            budget_pct=pct,
            requested_cap=cap,
            visited=selected,
            retrieval=cosine,
            target=target,
        )
        visits.append(selected)


def _append_sizeaware(rows, visits, request, fold, query, pct, cap, priority, cosine, arm_ids) -> None:
    view = request.data.tree.index_view()
    target = int(request.data.arrays["gt"][query])
    selected = bestfirst_order(view.roots, view.children, priority, cap)
    append_visit(
        rows,
        seed=fold.seed,
        fold=fold.index,
        query=query,
        site=int(fold.split.node_root[target]),
        arm=arm_ids["sizeaware"],
        budget_pct=pct,
        requested_cap=cap,
        visited=selected,
        retrieval=cosine,
        target=target,
    )
    visits.append(selected)


def _beam_rows(rows, visits, request, fold, queries, cosine, tdm, arm_ids) -> None:
    view, n_nodes = request.data.tree.index_view(), len(request.data.tree.nodes)
    targets = np.asarray(request.data.arrays["gt"], dtype=np.int64)
    for local, query in enumerate(queries):
        target, site = int(targets[query]), int(fold.split.node_root[targets[query]])
        for width in request.parameters["beam_widths"]:
            visit = beam_order(view.roots, view.children, tdm[local], int(width))
            pct = 100.0 * len(visit) / n_nodes
            reference = bestfirst_order(view.roots, view.children, tdm[local], len(visit))
            for arm, selected in ((f"beam_w{width}", visit), (f"beam_w{width}_bestfirst", reference)):
                append_visit(
                    rows,
                    seed=fold.seed,
                    fold=fold.index,
                    query=int(query),
                    site=site,
                    arm=arm_ids[arm],
                    budget_pct=pct,
                    requested_cap=len(visit),
                    visited=selected,
                    retrieval=cosine[local],
                    target=target,
                )
                visits.append(selected)


def _fold_matrices(request: MechanismRequest, fold: Fold, members):
    size_module, size_record = _head("sizeaware", request, fold, members)
    tdm_module, tdm_record = _head("tdm", request, fold, members)
    queries = np.asarray(fold.split.test_q, dtype=np.int64)
    cosine = np.asarray(
        request.data.arrays["query_emb"][queries] @ request.data.arrays["node_emb"].T,
        dtype=np.float32,
    )
    size = _matrix(size_module, request, queries).astype(np.float16).astype(np.float32)
    tdm = _matrix(tdm_module, request, queries)
    return queries, cosine, size, tdm, size_module, (size_record, tdm_record)


def _zoom_candidates(parameters: Mapping[str, Any]):
    return tuple(
        {"threshold": float(threshold), "depth_bias": float(bias)}
        for threshold in parameters["zoom_thresholds"]
        for bias in parameters["zoom_depth_biases"]
    )


def _selection_candidates(name: str, parameters: Mapping[str, Any]):
    if name != "zoomsearch":
        raise ValueError(f"selection: expected zoomsearch, got {name}")
    return _zoom_candidates(parameters)


def _validation_matrices(request, fold, module):
    data = request.data
    queries = np.asarray(fold.split.val_q, dtype=np.int64)
    cosine = np.asarray(data.arrays["query_emb"][queries] @ data.arrays["node_emb"].T, dtype=np.float32)
    priority = _matrix(module, request, queries).astype(np.float16).astype(np.float32)
    return queries, cosine, priority


def _select_parameters(name, request, fold, cap, matrices):
    data, parameters = request.data, request.parameters
    queries, cosine, priority = matrices
    best = None
    for candidate in _selection_candidates(name, parameters):
        costs, hits = [], []
        for local, query in enumerate(queries):
            visit = _search_visit(
                name, priority[local], cosine[local], request, cap, int(query), fold.seed, parameters, candidate
            )
            target = int(data.arrays["gt"][query])
            rank = 1 + int((cosine[local, visit] > cosine[local, target]).sum()) if target in visit else cap + 1
            costs.append(len(visit))
            hits.append(target in visit and rank <= max(parameters["k_values"]))
        complexity = candidate.get("topk", candidate.get("depth_bias", 0.0))
        key = (abs(float(np.mean(costs)) - cap), -float(np.mean(hits)), complexity)
        if best is None or key < best[0]:
            best = (key, candidate)
    return dict(best[1])


def _arm_names(parameters: Mapping[str, Any]) -> tuple[str, ...]:
    names = ["sizeaware"]
    for width in parameters["beam_widths"]:
        names.extend((f"beam_w{width}", f"beam_w{width}_bestfirst"))
    for name in tuple(MECHANISM_SELECTORS):
        names.extend((name, f"{name}_bestfirst"))
    return tuple(names)


def _fold_selections(request, fold, module, selections):
    n_nodes = len(request.data.tree.nodes)
    matrices = _validation_matrices(request, fold, module)
    for pct in request.parameters["budget_pcts"]:
        cap = max(len(request.data.tree.index_view().roots) + 1, int(float(pct) * n_nodes / 100.0))
        key = f"s{fold.seed}f{fold.index}@{pct:g}"
        selections[key] = _select_parameters(
            "zoomsearch",
            request,
            fold,
            cap,
            matrices,
        )


def _fold_rows(request, fold, matrices, arm_ids, rows, visits, selections) -> None:
    queries, cosine, size, tdm, size_module = matrices
    limit = request.parameters["query_limit"]
    count = len(queries) if limit is None else min(len(queries), int(limit))
    eval_queries, eval_cosine = queries[:count], cosine[:count]
    _beam_rows(rows, visits, request, fold, eval_queries, eval_cosine, tdm[:count], arm_ids)
    _fold_selections(request, fold, size_module, selections)
    for local, query in enumerate(eval_queries):
        for pct in request.parameters["budget_pcts"]:
            cap = max(
                len(request.data.tree.index_view().roots) + 1, int(float(pct) * len(request.data.tree.nodes) / 100.0)
            )
            key = f"s{fold.seed}f{fold.index}@{pct:g}"
            _append_sizeaware(
                rows, visits, request, fold, int(query), float(pct), cap, size[local], cosine[local], arm_ids
            )
            for mechanism in tuple(MECHANISM_SELECTORS):
                selected = selections.get(key) if mechanism == "zoomsearch" else None
                _append_pair(
                    rows,
                    visits,
                    request=request,
                    fold=fold,
                    query=int(query),
                    pct=float(pct),
                    cap=cap,
                    mechanism=mechanism,
                    priority=size[local],
                    cosine=cosine[local],
                    arm_ids=arm_ids,
                    parameters=request.parameters,
                    selected=selected,
                )


def _evaluate_mechanisms(request: MechanismRequest):
    parameters, data = request.parameters, request.data
    arms = _arm_names(parameters)
    arm_ids = {name: index for index, name in enumerate(arms)}
    rows, visits, head_records, sidecar = empty_rows(), [], [], {}
    selections = {}
    members = subtree_member_rows(data.tree)
    for seed in parameters["seeds"]:
        folds = site_kfold(
            data.tree,
            data.arrays["gt"],
            k=parameters["k"],
            seed=seed,
            val_frac=parameters["val_frac"],
            strict_nodes=True,
        )
        query_fold = np.full(len(data.arrays["query_emb"]), -1, dtype=np.int16)
        for fold in folds:
            query_fold[np.asarray(fold.split.test_q, dtype=np.int64)] = fold.index
            queries, cosine, size, tdm, size_module, records = _fold_matrices(request, fold, members)
            head_records.extend(records)
            sidecar[f"sizeaware_bound_s{seed}_f{fold.index}"] = size.astype(np.float16)
            matrices = queries, cosine, size, tdm, size_module
            _fold_rows(request, fold, matrices, arm_ids, rows, visits, selections)
        if bool((query_fold < 0).any()):
            raise RuntimeError(f"query folds: expected complete assignment, got seed {seed}")
        sidecar[f"query_fold_s{seed}"] = query_fold
    sidecar["meta_json"] = np.asarray(
        json.dumps(
            {
                "format": "geodive.boundmats.v1",
                "identity": data.identity,
                "n_queries": len(data.arrays["query_emb"]),
                "n_nodes": len(data.tree.nodes),
                "arms": ["sizeaware"],
                "k": int(parameters["k"]),
                "seeds": list(parameters["seeds"]),
                "dtype": "float16",
                "row_order": "ascending query indices where query_fold_s{seed} equals fold",
            },
            sort_keys=True,
        )
    )
    records = make_canonical_records(arms, rows, visits)
    head_payload = {
        "records": tuple(head_records),
        "cache_identity": {
            "identity": data.identity,
            "n_nodes": len(data.tree.nodes),
            "n_queries": len(data.arrays["query_emb"]),
        },
    }
    artifacts = {"bound_mats": ("npz", sidecar), "heads": ("head_records", head_payload)}
    details = {
        "beam_widths": list(parameters["beam_widths"]),
        "levelsync_topk": int(parameters["levelsync_topk"]),
        "zoomsearch_selection": selections,
        "reference": "exact_cap_bestfirst",
        "sidecar_dtype": "float16",
    }
    return comparison_output(
        records,
        preset=request.preset,
        dataset=str(data.metadata.get("dataset", "")),
        k_values=parameters["k_values"],
        details=details,
        artifacts=artifacts,
    )


def admissibility_statistics(bound: np.ndarray, oracle: np.ndarray) -> dict[str, float | int]:
    """Summarize how often fitted bounds cover exact subtree maxima."""
    fitted, exact = np.asarray(bound, np.float32), np.asarray(oracle, np.float32)
    if fitted.shape != exact.shape or fitted.ndim != 2:
        raise ValueError(f"matrices: expected aligned two-dimensional values, got {fitted.shape} and {exact.shape}")
    gap = fitted - exact
    return {
        "n": int(gap.size),
        "admissible_pct": 100.0 * float((gap >= 0).mean()),
        "mean_slack": float(gap.mean()),
        "p01_slack": float(np.quantile(gap, 0.01)),
        "worst_violation": float(min(0.0, gap.min())),
    }


def _evaluate_admissibility(request: MechanismRequest):
    data, parameters = request.data, request.parameters
    rows, cells, heads = empty_rows(), {}, []
    members = subtree_member_rows(data.tree)
    arms = ("sizeaware_admissibility",)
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
            module, record = _head("sizeaware", request, fold, members)
            heads.append(record)
            queries = np.asarray(fold.split.test_q, dtype=np.int64)
            if parameters["query_limit"] is not None:
                queries = queries[: int(parameters["query_limit"])]
            fitted = _matrix(module, request, queries)
            cosine = cosine_matrices(data.arrays["query_emb"][queries], data.arrays["node_emb"], device=request.device)
            exact = np.stack([oracle_priority(row, data.tree) for row in cosine])
            cells[f"s{seed}f{fold.index}"] = admissibility_statistics(fitted, exact)
            for local, query in enumerate(queries):
                valid = bool(np.all(fitted[local] >= exact[local]))
                target = int(data.arrays["gt"][query])
                rows["seed"].append(seed)
                rows["fold"].append(fold.index)
                rows["query"].append(query)
                rows["site"].append(int(fold.split.node_root[target]))
                rows["arm"].append(0)
                rows["budget_pct"].append(100.0)
                rows["requested_cap"].append(len(data.tree.nodes))
                rows["realized_cap"].append(len(data.tree.nodes))
                rows["reached"].append(int(valid))
                rows["rank"].append(1 if valid else 2)
    records = make_canonical_records(arms, rows)
    head_payload = {
        "records": tuple(heads),
        "cache_identity": {
            "identity": data.identity,
            "n_nodes": len(data.tree.nodes),
            "n_queries": len(data.arrays["query_emb"]),
        },
    }
    artifacts = {"heads": ("head_records", head_payload)}
    return comparison_output(
        records,
        preset=request.preset,
        dataset=str(data.metadata.get("dataset", "")),
        k_values=(1,),
        details={"cells": cells},
        artifacts=artifacts,
    )


def evaluate(request: MechanismRequest):
    """Dispatch the traversal or admissibility preset."""
    if request.preset == "mechanisms.paper":
        return _evaluate_mechanisms(request)
    if request.preset == "mechanisms.admissibility":
        return _evaluate_admissibility(request)
    raise ValueError(f"preset: expected mechanisms preset, got {request.preset}")


PRESETS = (
    ComparisonSpec("mechanisms.paper", "fit_seed", "whole_child_batch", prepare, evaluate),
    ComparisonSpec("mechanisms.admissibility", "fit_seed", "diagnostic", prepare, evaluate),
)


__all__ = ["MECHANISM_SELECTORS", "PRESETS", "admissibility_statistics"]

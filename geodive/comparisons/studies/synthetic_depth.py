"""Measure best-first behavior on seeded complete synthetic forests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geodive.comparisons.spec import ComparisonSpec, comparison_output
from geodive.descent.search import bestfirst_order
from geodive.records import append_visit, make_canonical_records, empty_rows


@dataclass(frozen=True)
class SyntheticRequest:
    """Hold the fully resolved synthetic protocol."""

    parameters: Mapping[str, Any]


def prepare(config: Any) -> SyntheticRequest:
    """Resolve the selected synthetic parameter block."""
    return SyntheticRequest(config.parameters)


def build_tree_arrays(depth: int) -> dict[str, Any]:
    """Build topology arrays for one complete four-way tree."""
    counts = [4**level for level in range(int(depth) + 1)]
    offsets = np.cumsum([0, *counts])
    n_nodes = int(offsets[-1])
    level = np.zeros(n_nodes, dtype=np.int32)
    parent = np.full(n_nodes, -1, dtype=np.int64)
    for current in range(int(depth) + 1):
        level[offsets[current] : offsets[current + 1]] = current
        if current:
            local = np.arange(counts[current])
            parent[offsets[current] + local] = offsets[current - 1] + local // 4
    children = [[] for _ in range(n_nodes)]
    for child, parent_index in enumerate(parent):
        if parent_index >= 0:
            children[int(parent_index)].append(child)
    return {
        "n_nodes": n_nodes,
        "offsets": offsets,
        "level": level,
        "parent": parent,
        "children": children,
        "depth": int(depth),
    }


def sample_forest(
    tree: Mapping[str, Any],
    rng: np.random.Generator,
    *,
    n_trees: int,
    dim: int,
    rho: float,
) -> np.ndarray:
    """Sample normalized hierarchical-diffusion embeddings."""
    embedding = np.zeros((n_trees, tree["n_nodes"], dim), dtype=np.float32)
    roots = rng.standard_normal((n_trees, dim)).astype(np.float32)
    embedding[:, 0] = roots / np.linalg.norm(roots, axis=-1, keepdims=True)
    noise_weight = np.sqrt(1.0 - float(rho) ** 2)
    offsets, parent = tree["offsets"], tree["parent"]
    for level in range(1, tree["depth"] + 1):
        lower, upper = offsets[level], offsets[level + 1]
        source = embedding[:, parent[lower:upper]]
        noise = rng.standard_normal(source.shape).astype(np.float32)
        noise /= np.linalg.norm(noise, axis=-1, keepdims=True)
        children = float(rho) * source + noise_weight * noise
        embedding[:, lower:upper] = children / np.linalg.norm(children, axis=-1, keepdims=True)
    return embedding


def make_queries(
    tree: Mapping[str, Any],
    embedding: np.ndarray,
    rng: np.random.Generator,
    *,
    n_queries: int,
    query_mix: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample target leaves and correlated normalized queries."""
    leaf_start = int(tree["offsets"][tree["depth"]])
    tree_ids = rng.integers(0, len(embedding), int(n_queries))
    leaf_ids = rng.integers(leaf_start, tree["n_nodes"], int(n_queries))
    targets = embedding[tree_ids, leaf_ids]
    noise = rng.standard_normal(targets.shape).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=-1, keepdims=True)
    queries = float(query_mix) * targets + np.sqrt(1.0 - float(query_mix) ** 2) * noise
    queries /= np.linalg.norm(queries, axis=-1, keepdims=True)
    return queries, tree_ids, leaf_ids


def subtree_leaf_max(tree: Mapping[str, Any], scores: np.ndarray) -> np.ndarray:
    """Compute exact per-node maximum leaf scores."""
    leaf_start = int(tree["offsets"][tree["depth"]])
    output = np.empty_like(scores)
    output[:, leaf_start:] = scores[:, leaf_start:]
    for level in range(tree["depth"] - 1, -1, -1):
        lower, upper = tree["offsets"][level : level + 2]
        child_lower = tree["offsets"][level + 1]
        child_upper = tree["offsets"][level + 2]
        children = output[:, child_lower:child_upper].reshape(len(scores), upper - lower, 4)
        output[:, lower:upper] = children.max(axis=2)
    return output


def calibrate_q99_lift(
    tree: Mapping[str, Any],
    seed: int,
    parameters: Mapping[str, Any],
) -> dict[int, float]:
    """Calibrate per-level lifts on an independent forest."""
    rng = np.random.default_rng(int(seed))
    embedding = sample_forest(tree, rng, n_trees=parameters["n_trees"], dim=parameters["dim"], rho=parameters["rho"])
    queries, tree_ids, _ = make_queries(tree, embedding, rng, n_queries=200, query_mix=parameters["query_mix"])
    lifts = {level: [] for level in range(tree["depth"])}
    for query, tree_id in zip(queries, tree_ids):
        scores = embedding[tree_id] @ query
        maxima = subtree_leaf_max(tree, scores[None])[0]
        for level in lifts:
            lower, upper = tree["offsets"][level : level + 2]
            lifts[level].append(maxima[lower:upper] - scores[lower:upper])
    quantile = float(parameters["quantile"])
    return {level: float(np.quantile(np.concatenate(values), quantile)) for level, values in lifts.items()}


def _forest_children(tree: Mapping[str, Any], n_trees: int) -> tuple[list[int], list[list[int]]]:
    n_nodes = int(tree["n_nodes"])
    roots = [tree_id * n_nodes for tree_id in range(int(n_trees))]
    children = [[] for _ in range(n_nodes * int(n_trees))]
    for tree_id in range(int(n_trees)):
        offset = tree_id * n_nodes
        for node, values in enumerate(tree["children"]):
            children[offset + node] = [offset + int(child) for child in values]
    return roots, children


def _priorities(
    arm: str,
    tree: Mapping[str, Any],
    scores: np.ndarray,
    lifts: Mapping[int, float],
) -> np.ndarray:
    if arm == "oracle":
        return subtree_leaf_max(tree, scores)
    if arm == "size_lift":
        additive = np.zeros(tree["n_nodes"], dtype=np.float32)
        for level, value in lifts.items():
            lower, upper = tree["offsets"][level : level + 2]
            additive[lower:upper] = value
        return scores + additive[None]
    if arm == "cosine":
        return scores
    raise ValueError(f"arm: expected one of ['cosine', 'size_lift', 'oracle'], got {arm!r}")


def _run_cell(
    tree: Mapping[str, Any],
    embedding: np.ndarray,
    queries: np.ndarray,
    tree_ids: np.ndarray,
    leaf_ids: np.ndarray,
    arm: str,
    lifts: Mapping[int, float],
    budget_pcts: Sequence[float],
    rows: dict[str, list[Any]],
    arm_index: int,
    seed: int,
) -> dict[str, float]:
    roots, children = _forest_children(tree, len(embedding))
    n_total = len(children)
    caps = [int(np.floor(float(pct) * n_total / 100.0)) for pct in budget_pcts]
    reached = np.zeros((len(caps), len(queries)), dtype=np.bool_)
    for query_id, query in enumerate(queries):
        scores = np.einsum("tnd,d->tn", embedding, query)
        priority = _priorities(arm, tree, scores, lifts).reshape(-1)
        order = bestfirst_order(roots, children, priority, caps[-1])
        target = int(tree_ids[query_id]) * tree["n_nodes"] + int(leaf_ids[query_id])
        retrieval = scores.reshape(-1)
        for budget_index, (pct, cap) in enumerate(zip(budget_pcts, caps)):
            visit = order[:cap]
            append_visit(
                rows,
                seed=seed,
                fold=tree["depth"],
                query=query_id,
                site=int(tree_ids[query_id]),
                arm=arm_index,
                budget_pct=float(pct),
                requested_cap=cap,
                visited=visit,
                retrieval=retrieval,
                target=target,
            )
            reached[budget_index, query_id] = target in visit
    return {f"reach@{pct:g}": float(100.0 * reached[index].mean()) for index, pct in enumerate(budget_pcts)}


def run_experiment(parameters: Mapping[str, Any]):
    """Run the complete seeded experiment and return records plus reference cells."""
    arms = ("cosine", "size_lift", "oracle")
    rows, calibration, cells = empty_rows(), {}, {}
    for depth in parameters["depths"]:
        tree = build_tree_arrays(int(depth))
        lifts = calibrate_q99_lift(tree, int(parameters["calibration_seed_offset"]) + int(depth), parameters)
        calibration[str(depth)] = lifts
        for seed in parameters["seeds"]:
            rng = np.random.default_rng(int(seed) * 1000 + int(depth))
            embedding = sample_forest(
                tree, rng, n_trees=parameters["n_trees"], dim=parameters["dim"], rho=parameters["rho"]
            )
            queries, tree_ids, leaf_ids = make_queries(
                tree,
                embedding,
                rng,
                n_queries=parameters["n_queries"],
                query_mix=parameters["query_mix"],
            )
            for arm_index, arm in enumerate(arms):
                key = f"{depth}/{arm}/{seed}"
                cells[key] = _run_cell(
                    tree,
                    embedding,
                    queries,
                    tree_ids,
                    leaf_ids,
                    arm,
                    lifts,
                    parameters["budget_pcts"],
                    rows,
                    arm_index,
                    int(seed),
                )
    return make_canonical_records(arms, rows), _reference_result(parameters, calibration, cells, arms)


def _reference_result(parameters, calibration, cells, arms):
    meta = {
        "d_dim": parameters["dim"],
        "n_trees": parameters["n_trees"],
        "depths": list(parameters["depths"]),
        "rho_parent_child": parameters["rho"],
        "q_mix": parameters["query_mix"],
        "n_queries": parameters["n_queries"],
        "seeds": list(parameters["seeds"]),
        "q99": parameters["quantile"],
        "budgets_pct": list(parameters["budget_pcts"]),
        "note": "complete 4-ary forests; hierarchical diffusion on the sphere; q99 lift calibrated on seed+100 forests",
    }
    summary = {}
    for depth in parameters["depths"]:
        for arm in arms:
            for pct in parameters["budget_pcts"]:
                values = [cells[f"{depth}/{arm}/{seed}"][f"reach@{pct:g}"] for seed in parameters["seeds"]]
                summary[f"{depth}/{arm}/reach@{pct:g}"] = {
                    "mean": float(np.mean(values)),
                    "lo": float(np.min(values)),
                    "hi": float(np.max(values)),
                }
    serialized_calibration = {
        str(depth): {str(level): value for level, value in lifts.items()} for depth, lifts in calibration.items()
    }
    return {"meta": meta, "calibration": serialized_calibration, "cells": cells, "summary": summary}


def evaluate(request: SyntheticRequest):
    """Evaluate the synthetic preset through exact-cap best-first search."""
    records, experiment = run_experiment(request.parameters)
    return comparison_output(
        records,
        preset="synthetic_depth.paper",
        dataset="synthetic_depth",
        k_values=(1,),
        details={"experiment": experiment},
    )


PRESETS = (ComparisonSpec("synthetic_depth.paper", "forest_seed", "exact_cap", prepare, evaluate),)


__all__ = [
    "PRESETS",
    "build_tree_arrays",
    "calibrate_q99_lift",
    "make_queries",
    "run_experiment",
    "sample_forest",
    "subtree_leaf_max",
]

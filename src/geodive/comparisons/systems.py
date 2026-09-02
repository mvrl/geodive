"""Measure traversal, ANN, and exhaustive-gallery systems costs."""

from __future__ import annotations

import heapq
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from geodive.comparisons.common import ArmSpec, ComparisonOutput
from geodive.descent import load_descent_data
from geodive.records import CanonicalRecords, read_canonical_records


@dataclass(frozen=True)
class TraversalTrace:
    """Store cumulative checkpoint timings and visit order."""

    seconds: Mapping[int, float]
    n_scored: Mapping[int, int]
    visit_order: tuple[int, ...]
    terminated_early: bool = False


def _budgets(roots: Sequence[int], children: Sequence[Sequence[int]], budgets: Sequence[int]) -> list[int]:
    values = sorted(set(int(value) for value in budgets))
    if not values or values[0] < len(set(roots)) or values[-1] > len(children):
        raise ValueError(f"budgets: expected values in [{len(set(roots))}, {len(children)}], got {values}")
    return values


def serial_bestfirst_checkpoints(
    roots: Sequence[int], children: Sequence[Sequence[int]],
    score_nodes: Callable[[Sequence[int]], np.ndarray], budgets: Sequence[int],
    *, clock: Callable[[], float] = time.perf_counter,
) -> TraversalTrace:
    """Measure uninterrupted exact-cap best-first scoring checkpoints."""
    checkpoints, roots = _budgets(roots, children, budgets), list(dict.fromkeys(map(int, roots)))
    started = clock(); root_score = np.asarray(score_nodes(roots), dtype=np.float32)
    if root_score.shape != (len(roots),):
        raise ValueError(f"score_nodes: expected {len(roots)} scores, got {root_score.shape}")
    heap = [(-float(score), node) for score, node in zip(root_score, roots)]; heapq.heapify(heap)
    seen, order, pending = set(roots), list(roots), []
    seconds, n_scored = {}, {}
    for budget in checkpoints:
        while len(order) < budget:
            while not pending and heap:
                _, node = heapq.heappop(heap)
                pending = [int(child) for child in children[node] if int(child) not in seen]
            if not pending: raise RuntimeError(f"tree: expected reach budget {budget}, got exhaustion at {len(order)}")
            count = min(budget - len(order), len(pending)); batch, pending = pending[:count], pending[count:]
            score = np.asarray(score_nodes(batch), dtype=np.float32)
            if score.shape != (len(batch),):
                raise ValueError(f"score_nodes: expected {len(batch)} scores, got {score.shape}")
            for value, node in zip(score, batch):
                seen.add(node); order.append(node); heapq.heappush(heap, (-float(value), node))
        seconds[budget], n_scored[budget] = float(clock() - started), len(order)
    return TraversalTrace(seconds, n_scored, tuple(order))


class BatchedDynamicBeamSearch:
    """Measure level-synchronous dynamic beam checkpoints."""

    def __init__(self, beam: int = 64) -> None:
        if int(beam) <= 0:
            raise ValueError(f"beam: expected positive integer, got {beam}")
        self.beam = int(beam)

    def checkpoints(self, roots, children, score_nodes, budgets, *, clock=time.perf_counter):
        """Score only children reached by the beam frontier."""
        checkpoints = _budgets(roots, children, budgets)
        roots = list(dict.fromkeys(map(int, roots))); started = clock()
        score = np.asarray(score_nodes(roots), np.float32)
        if score.shape != (len(roots),):
            raise ValueError(f"score_nodes: expected {len(roots)} scores, got {score.shape}")
        frontier, seen, order = list(zip(score.tolist(), roots)), set(roots), list(roots)
        seconds, counts, pending, following = {}, {}, [], []
        for index, budget in enumerate(checkpoints):
            while len(order) < budget:
                if not pending:
                    selected = sorted(frontier, reverse=True)[: self.beam]
                    pending = list(dict.fromkeys(
                        int(child) for _, node in selected for child in children[node] if int(child) not in seen
                    ))
                    following = []
                    if not pending:
                        elapsed = float(clock() - started)
                        for remaining in checkpoints[index:]:
                            seconds[remaining], counts[remaining] = elapsed, len(order)
                        return TraversalTrace(seconds, counts, tuple(order), True)
                take = min(budget - len(order), len(pending)); batch, pending = pending[:take], pending[take:]
                score = np.asarray(score_nodes(batch), np.float32)
                if score.shape != (len(batch),):
                    raise ValueError(f"score_nodes: expected {len(batch)} scores, got {score.shape}")
                for value, node in zip(score, batch):
                    seen.add(node); order.append(node); following.append((float(value), node))
                if not pending: frontier = following
            seconds[budget], counts[budget] = float(clock() - started), len(order)
        return TraversalTrace(seconds, counts, tuple(order))


def percentile_summary(values: Sequence[float], scale: float = 1.0) -> dict[str, float | int]:
    """Return count, mean, and standard latency percentiles."""
    array = np.asarray(values, dtype=np.float64) * float(scale)
    if array.ndim != 1 or not len(array):
        raise ValueError(f"values: expected non-empty vector, got {array.shape}")
    return {"n": len(array), "mean": float(array.mean()), "p50": float(np.percentile(array, 50)),
            "p95": float(np.percentile(array, 95)), "p99": float(np.percentile(array, 99))}


def ann_amortization(query_seconds: float) -> dict[str, Any]:
    """Apply the fixed full-gallery pre-encode amortization convention."""
    query, pre_encode, descent_fraction = float(query_seconds), 44.9, 0.10
    if not np.isfinite(query) or query < 0:
        raise ValueError(f"query_seconds: expected non-negative finite value, got {query_seconds}")
    denominator = pre_encode * descent_fraction - query
    return {"seconds_per_query": {str(count): pre_encode / count + query
                                  for count in (1, 10, 100, 1000, 5000)},
            "crossover_queries": None if denominator <= 0 else pre_encode / denominator}


def _read_json(path: str, field: str) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file(): raise ValueError(f"{field}: expected readable JSON, got {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{field}: expected JSON object, got {type(payload).__name__}")
    return payload


def cached_exhaustive_query_seconds(
    gallery: np.ndarray, queries: np.ndarray, *, warmup: int, repeats: int,
) -> list[float]:
    """Time thin full-gallery inner-product queries over cached embeddings."""
    nodes, query = np.asarray(gallery, np.float32), np.asarray(queries, np.float32)
    if nodes.ndim != 2 or query.ndim != 2 or nodes.shape[1] != query.shape[1]:
        raise ValueError(f"embeddings: expected aligned [N,D] and [Q,D], got {nodes.shape} and {query.shape}")
    if len(query) == 0 or int(warmup) < 0 or int(repeats) <= 0:
        raise ValueError(f"timing: expected queries, non-negative warmup, and positive repeats, got {len(query)}, {warmup}, {repeats}")
    for _ in range(int(warmup)): _ = query @ nodes.T
    seconds = []
    for _ in range(int(repeats)):
        started = time.perf_counter(); _ = query @ nodes.T
        seconds.append((time.perf_counter() - started) / len(query))
    return seconds


def _add_system_column(records: CanonicalRecords, values: np.ndarray) -> CanonicalRecords:
    columns = dict(records.columns)
    if values.shape != (len(records),):
        raise ValueError(f"decision_seconds: expected {len(records)} values, got {values.shape}")
    columns["decision_seconds"] = values
    return CanonicalRecords(records.arms, columns, records.visits)


def prepare(config: Any):
    """Read the canonical replay records and timing inputs."""
    records = read_canonical_records(config.parameters["records"])
    data = load_descent_data(config.parameters["cache"])
    latency = _read_json(config.parameters["latency_measurement"], "latency_measurement")
    ann = _read_json(config.parameters["ann_query_seconds"], "ann_query_seconds")
    expected = (len(data.tree.nodes), len(data.arrays["query_emb"]))
    observed = (int(ann.get("meta", {}).get("N", -1)), int(ann.get("meta", {}).get("n_queries", -1)))
    if observed != expected:
        raise ValueError(f"ann identity: expected {expected}, got {observed}")
    latency_nodes = int(latency.get("protocol", {}).get("n_nodes", -1))
    if latency_nodes != expected[0]:
        raise ValueError(f"latency identity: expected {expected[0]} nodes, got {latency_nodes}")
    measured = sorted(int(row["budget_nodes"]) for row in
                      latency.get("serial_best_first_sizeaware", {}).get("budgets", {}).values())
    if measured != sorted(map(int, config.parameters["budgets"])):
        raise ValueError(f"latency budgets: expected {sorted(config.parameters['budgets'])}, got {measured}")
    return config, records, data, latency, ann


def evaluate(prepared):
    """Attach systems timing summaries without changing scientific rows."""
    config, records, data, latency, ann = prepared; parameters = config.parameters
    limit = min(int(parameters["query_limit"]), len(data.arrays["query_emb"]))
    exhaustive = cached_exhaustive_query_seconds(
        data.arrays["node_emb"], data.arrays["query_emb"][:limit],
        warmup=parameters["warmup"], repeats=parameters["repeats"],
    )
    decision = np.asarray(records.columns.get("decision_seconds", np.zeros(len(records))), dtype=np.float64)
    output_records = _add_system_column(records, decision)
    details = {"traversal": percentile_summary(decision),
               "latency_measurement": latency, "ann_query_seconds": ann,
               "exhaustive_gallery": percentile_summary(exhaustive)}
    summary = {"schema_version": 1, "method": "compare", "preset": "systems.paper",
               "dataset": "systems", "metrics": {}, "fit": {}, "details": details, "status": "ok"}
    return ComparisonOutput(output_records, summary, {})


PRESETS = (ArmSpec("systems.paper", "runtime_repeat", "wall_seconds", prepare, evaluate),)


__all__ = [
    "BatchedDynamicBeamSearch", "PRESETS", "TraversalTrace", "cached_exhaustive_query_seconds",
    "ann_amortization", "percentile_summary",
    "serial_bestfirst_checkpoints",
]

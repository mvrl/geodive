"""Combine recorded traversal and ANN timings with measured exhaustive batch throughput."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geodive.comparisons.spec import ComparisonSpec, ComparisonOutput
from geodive.descent import load_descent_data
from geodive.records import read_canonical_records


def percentile_summary(values: Sequence[float], scale: float = 1.0) -> dict[str, float | int]:
    """Return count, mean, and standard latency percentiles."""
    array = np.asarray(values, dtype=np.float64) * float(scale)
    if array.ndim != 1 or not len(array):
        raise ValueError(f"values: expected non-empty vector, got {array.shape}")
    return {
        "n": len(array),
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
    }


def _read_json(path: str, field: str) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"{field}: expected readable JSON, got {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{field}: expected JSON object, got {type(payload).__name__}")
    return payload


def cached_exhaustive_query_seconds(
    gallery: np.ndarray,
    queries: np.ndarray,
    *,
    warmup: int,
    repeats: int,
) -> list[float]:
    """Return repeated full-gallery batch durations divided by the query count."""
    nodes, query = np.asarray(gallery, np.float32), np.asarray(queries, np.float32)
    if nodes.ndim != 2 or query.ndim != 2 or nodes.shape[1] != query.shape[1]:
        raise ValueError(f"embeddings: expected aligned [N,D] and [Q,D], got {nodes.shape} and {query.shape}")
    if len(query) == 0 or int(warmup) < 0 or int(repeats) <= 0:
        raise ValueError(
            f"timing: expected queries, non-negative warmup, and positive repeats, "
            f"got {len(query)}, {warmup}, {repeats}"
        )
    for _ in range(int(warmup)):
        _ = query @ nodes.T
    seconds = []
    for _ in range(int(repeats)):
        started = time.perf_counter()
        _ = query @ nodes.T
        seconds.append((time.perf_counter() - started) / len(query))
    return seconds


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
    measured = sorted(
        int(row["budget_nodes"]) for row in latency.get("serial_best_first_sizeaware", {}).get("budgets", {}).values()
    )
    if measured != sorted(map(int, config.parameters["budgets"])):
        raise ValueError(f"latency budgets: expected {sorted(config.parameters['budgets'])}, got {measured}")
    return config, records, data, latency, ann


def evaluate(prepared):
    """Attach systems timing summaries without changing scientific rows."""
    config, records, data, latency, ann = prepared
    parameters = config.parameters
    limit = min(int(parameters["query_limit"]), len(data.arrays["query_emb"]))
    exhaustive = cached_exhaustive_query_seconds(
        data.arrays["node_emb"],
        data.arrays["query_emb"][:limit],
        warmup=parameters["warmup"],
        repeats=parameters["repeats"],
    )
    traversal = latency["serial_best_first_sizeaware"]
    details = {
        "traversal": traversal,
        "latency_measurement": latency,
        "ann_query_seconds": ann,
        "exhaustive_gallery": percentile_summary(exhaustive),
    }
    summary = {
        "schema_version": 1,
        "method": "compare",
        "preset": "systems.paper",
        "dataset": "systems",
        "metrics": {},
        "fit": {},
        "details": details,
        "status": "ok",
    }
    return ComparisonOutput(records, summary, {})


PRESETS = (ComparisonSpec("systems.paper", "runtime_repeat", "wall_seconds", prepare, evaluate),)


__all__ = ["PRESETS", "cached_exhaustive_query_seconds", "percentile_summary"]

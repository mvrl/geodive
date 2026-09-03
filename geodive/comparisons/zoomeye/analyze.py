"""Pool ZoomEye cohorts under native and harmonized cosine rankings."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from geodive.cache.schema import validate_bound_cache
from geodive.compare_config import LLAVA_MODEL, QWEN3_MODEL
from geodive.comparisons.zoomeye.manifest import sha256_json
from geodive.io import artifact_sibling, atomic_write
from geodive.tree import PyramidTree

BUDGET_PCTS = (1.5, 2.0, 3.0, 5.0, 10.0, 25.0)
NATIVE_RANKING = "native_existence_confidence"
COSINE_RANKING = "harmonized_plain_cosine"


@dataclass(frozen=True)
class CacheData:
    """Hold the arrays and identities needed for replay."""

    node_embeddings: np.ndarray
    query_embeddings: np.ndarray
    targets: np.ndarray
    node_ids: tuple[str, ...]
    tile_to_index: Mapping[str, int]
    roots: tuple[str, ...]


@dataclass(frozen=True)
class RunAnalysis:
    """Hold one cohort's table and query-level outcomes."""

    source: str
    engine: str
    arm: str
    requested: int
    complete: int
    failed: int
    outcomes: tuple[dict[str, Any], ...]
    table: Mapping[str, Mapping[str, Any]]
    wall_seconds: tuple[float, ...]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}.line: expected JSON at {line_number}, got invalid") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}.line: expected mapping at {line_number}, got {type(row).__name__}")
            rows.append(row)
    return rows


def load_cache(cache_stem: str | Path) -> CacheData:
    """Load and validate the bound-cache arrays used by the analyzer."""
    info = validate_bound_cache(cache_stem)
    with np.load(artifact_sibling(info.stem, ".npz"), allow_pickle=False) as archive:
        node = np.asarray(archive["node_emb"], dtype=np.float32)
        query = np.asarray(archive["query_emb"], dtype=np.float32)
        targets = np.asarray(archive["gt"], dtype=np.int64)
    node_ids = tuple(map(str, info.metadata["node_ids"]))
    if len(node_ids) != len(set(node_ids)) or len(node) != len(node_ids):
        raise ValueError(f"cache.node_ids: expected {len(node)} unique aligned ids, got {len(node_ids)}")
    tree = PyramidTree(node_ids)
    return CacheData(node, query, targets, node_ids, {tile: i for i, tile in enumerate(node_ids)}, tree.natural_roots())


def budget_caps(n_nodes: int, n_roots: int) -> dict[float, int]:
    """Return floor-rounded caps with the all-roots minimum."""
    return {pct: max(n_roots, int(math.floor(n_nodes * pct / 100.0))) for pct in BUDGET_PCTS}


def cosine_outcome(order: Sequence[str], target: str, parent: int, cap: int, cache: CacheData) -> tuple[bool, int]:
    """Rank a reached target by strict-greater cosine over one prefix."""
    prefix = tuple(order[:cap])
    if len(prefix) != cap or len(prefix) != len(set(prefix)):
        raise ValueError(f"visit_order: expected {cap} unique prefix tiles, got {len(prefix)}")
    reached = target in prefix
    if not reached:
        return False, cap + 1
    indices = np.asarray([cache.tile_to_index[tile] for tile in prefix], dtype=np.int64)
    query = cache.query_embeddings[parent]
    scores = np.asarray(cache.node_embeddings[indices] @ query, dtype=np.float32)
    score = scores[prefix.index(target)]
    rank = 1 + int(np.sum(scores > score))
    return True, rank


def _checkpoint_native(row: Mapping[str, Any], target: str, cap: int) -> int | None:
    checkpoint_key = "5" if cap <= 1030 else "10" if cap <= 2060 else "25"
    checkpoint = row.get("checkpoints", {}).get(checkpoint_key)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"query.checkpoints: expected {checkpoint_key} ranking, got missing")
    prefix = set(map(str, row["visit_order"][:cap]))
    ranking = [str(tile) for tile in checkpoint["all_visited_rank"] if str(tile) in prefix]
    if len(ranking) != cap:
        raise ValueError(f"query.native_ranking: expected {cap} prefix tiles, got {len(ranking)}")
    return ranking.index(target) + 1 if target in prefix else None


def _compact_native(visits: Sequence[Mapping[str, Any]], target: str, cap: int) -> int | None:
    prefix = visits[:cap]
    if len(prefix) != cap:
        raise ValueError(f"records: expected {cap} compact visits, got {len(prefix)}")
    ranking = sorted(prefix, key=lambda row: (-float(row["existence"]), int(row["step"]), str(row["tile"])))
    tiles = [str(row["tile"]) for row in ranking]
    return tiles.index(target) + 1 if target in tiles else None


def _record_sources(records: Sequence[Mapping[str, Any]]) -> tuple[dict[int, list[dict[str, Any]]], dict[tuple[int, int], dict[str, Any]]]:
    visits: dict[int, list[dict[str, Any]]] = defaultdict(list)
    custody: dict[tuple[int, int], dict[str, Any]] = {}
    for row in records:
        if set(row) == {"query", "step", "tile", "existence"}:
            visits[int(row["query"])].append(dict(row))
        elif isinstance(row.get("pct"), (int, float)):
            custody[(int(row["query"]), int(row["pct"]))] = dict(row)
    for query in visits:
        visits[query].sort(key=lambda row: int(row["step"]))
        steps = [int(row["step"]) for row in visits[query]]
        if steps != list(range(1, len(steps) + 1)):
            raise ValueError(f"records.step: expected consecutive values for query {query}, got gap")
    return visits, custody


def _manifest_shape(manifest: Mapping[str, Any]) -> tuple[int, int]:
    n_nodes = manifest.get("n_nodes", manifest.get("tree_stats", {}).get("n_nodes"))
    n_roots = manifest.get("n_roots", manifest.get("search_tree_stats", {}).get("n_roots"))
    if not isinstance(n_nodes, int) or not isinstance(n_roots, int):
        raise ValueError(f"run_manifest.tree: expected integer counts, got {(n_nodes, n_roots)}")
    return n_nodes, n_roots


def _query_outcomes(
    row: Mapping[str, Any], visits: Sequence[Mapping[str, Any]], custody: Mapping[tuple[int, int], Mapping[str, Any]],
    caps: Mapping[float, int], cache: CacheData,
) -> list[dict[str, Any]]:
    query = int(row["subset_index"])
    parent, target = int(row["parent_pool_index"]), str(row["target_tile"])
    if not 0 <= parent < len(cache.query_embeddings):
        raise ValueError(f"parent_pool_index: expected cache query index, got {parent}")
    if cache.node_ids[int(cache.targets[parent])] != target:
        raise ValueError(f"target_tile: expected {cache.node_ids[int(cache.targets[parent])]}, got {target}")
    order = tuple(map(str, row.get("visit_order", [visit["tile"] for visit in visits])))
    if order[: len(cache.roots)] != cache.roots:
        raise ValueError(f"visit_order: expected canonical roots first, got query {query}")
    outcomes = []
    for pct, cap in caps.items():
        native = _checkpoint_native(row, target, cap) if "visit_order" in row else _compact_native(visits, target, cap)
        reached, cosine = cosine_outcome(order, target, parent, cap, cache)
        if reached != (native is not None):
            raise ValueError(f"reach: expected ranking-invariant outcome, got query {query} at {pct}")
        record = custody.get((query, int(pct))) if pct in {5.0, 10.0, 25.0} else None
        if record is not None and (record.get("rank") != native or bool(record.get("reached")) != reached):
            raise ValueError(f"records.native: expected replay match, got query {query} at {pct}")
        outcomes.append({
            "query": query, "parent_pool_index": parent, "pct": pct, "cap": cap,
            "reached": reached, "native_rank": native, "cosine_rank": cosine,
        })
    return outcomes


def _metrics(rows: Sequence[Mapping[str, Any]], rank_key: str) -> dict[str, float | int]:
    ranks = [row[rank_key] for row in rows]
    numeric = np.asarray([math.inf if rank is None else int(rank) for rank in ranks])
    return {
        "reach": round(100.0 * np.mean([bool(row["reached"]) for row in rows]), 2),
        "R@1": round(100.0 * float(np.mean(numeric <= 1)), 2),
        "R@5": round(100.0 * float(np.mean(numeric <= 5)), 2),
        "R@10": round(100.0 * float(np.mean(numeric <= 10)), 2), "n": len(rows),
    }


def _table(outcomes: Sequence[Mapping[str, Any]], n_nodes: int) -> dict[str, dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for pct in BUDGET_PCTS:
        rows = [row for row in outcomes if float(row["pct"]) == pct]
        cap = int(rows[0]["cap"])
        table[str(pct)] = {
            "requested_encode_pct": pct, "actual_encode_pct": round(100.0 * cap / n_nodes, 8),
            "encoded_tile_count": cap, NATIVE_RANKING: _metrics(rows, "native_rank"),
            COSINE_RANKING: _metrics(rows, "cosine_rank"),
        }
    return table


def analyze_run(run_dir: str | Path, cache: CacheData) -> RunAnalysis:
    """Replay one cohort from checkpoint-rich or compact records."""
    source = Path(run_dir)
    manifest = json.loads((source / "run_manifest.json").read_text(encoding="utf-8"))
    rows = _jsonl(source / "queries.jsonl")
    complete = [row for row in rows if bool(row.get("complete"))]
    records = _jsonl(source / "records.jsonl")
    visits, custody = _record_sources(records)
    requested = int(manifest["n_queries_requested"])
    expected = (requested, int(manifest["n_queries_complete"]), int(manifest["n_queries_failed"]))
    if (len(rows), len(complete), len(rows) - len(complete)) != expected:
        raise ValueError(f"run_manifest.counts: expected {expected}, got {(len(rows), len(complete), len(rows) - len(complete))}")
    n_nodes, n_roots = _manifest_shape(manifest)
    if n_nodes != len(cache.node_ids) or n_roots != len(cache.roots):
        raise ValueError(f"run_manifest.tree: expected {(len(cache.node_ids), len(cache.roots))}, got {(n_nodes, n_roots)}")
    gallery_hash = manifest.get("ordered_gallery_sha256")
    if gallery_hash and gallery_hash != sha256_json(list(cache.node_ids)):
        raise ValueError(f"ordered_gallery_sha256: expected {gallery_hash}, got cache order")
    caps, outcomes = budget_caps(n_nodes, n_roots), []
    for row in complete:
        outcomes.extend(_query_outcomes(row, visits.get(int(row["subset_index"]), ()), custody, caps, cache))
    return RunAnalysis(
        str(source), str(manifest["engine"]), str(manifest["arm"]), requested, len(complete),
        len(rows) - len(complete), tuple(outcomes), _table(outcomes, n_nodes),
        tuple(float(row["wall_seconds"]) for row in complete),
    )


def _pooled(engine: str, runs: Sequence[RunAnalysis], n_nodes: int) -> dict[str, Any]:
    outcomes = tuple(row for run in runs for row in run.outcomes)
    queries = [int(row["query"]) for run in runs for row in run.outcomes if row["pct"] == BUDGET_PCTS[0]]
    if len(queries) != len(set(queries)):
        raise ValueError(f"cohort.query_indices: expected unique values for {engine}, got overlaps")
    return {
        "engine": engine, "cohorts": [run.source for run in runs], "n": len(queries),
        "table": _table(outcomes, n_nodes),
    }


def _pooled_rows(llava: Mapping[str, Any]) -> list[dict[str, float | int]]:
    rows = []
    for pct in BUDGET_PCTS:
        cell = llava["table"][str(pct)]
        rows.append({
            "budget_pct": pct, "reach": cell[NATIVE_RANKING]["reach"],
            "native_R@10": cell[NATIVE_RANKING]["R@10"], "cosine_R@10": cell[COSINE_RANKING]["R@10"],
        })
    return rows


def analyze(run_groups: Mapping[str, Sequence[str | Path]], cache_stem: str | Path) -> dict[str, Any]:
    """Pool the two fifty-query engine cohorts and report shared latency."""
    cache = load_cache(cache_stem)
    analyses = {name: tuple(analyze_run(path, cache) for path in paths) for name, paths in run_groups.items()}
    engines = {name: _pooled(runs[0].engine, runs, len(cache.node_ids)) for name, runs in analyses.items()}
    if "llava" not in engines or "qwen3" not in engines:
        raise ValueError(f"run_groups: expected llava and qwen3, got {sorted(engines)}")
    if engines["llava"]["engine"] != LLAVA_MODEL or engines["qwen3"]["engine"] != QWEN3_MODEL:
        raise ValueError("run_groups.engine: expected registered model identities, got mismatch")
    walls = [seconds for runs in analyses.values() for run in runs for seconds in run.wall_seconds]
    return {
        "schema_version": 1,
        "runs": {Path(run.source).name: {"engine": run.engine, "arm": run.arm, "n_requested": run.requested,
                 "n_complete": run.complete, "n_failed": run.failed, "table": run.table}
                 for runs in analyses.values() for run in runs},
        "engines": engines,
        "pooled_table": {"engine": "llava", "rows": _pooled_rows(engines["llava"])},
        "latency": {"n_completed_queries": len(walls), "median_hours": float(np.median(walls)) / 3600.0,
                    "display_hours": round(float(np.median(walls)) / 3600.0, 1)},
    }


def write_analysis(
    output: str | Path, run_groups: Mapping[str, Sequence[str | Path]], cache_stem: str | Path,
    *, mode: str = "error",
) -> dict[str, Any]:
    """Analyze cohorts and atomically write the resulting JSON."""
    artifact = analyze(run_groups, cache_stem)
    atomic_write(output, artifact, kind="json", mode=mode)
    return artifact


__all__ = [
    "BUDGET_PCTS", "COSINE_RANKING", "NATIVE_RANKING", "RunAnalysis", "analyze", "analyze_run",
    "budget_caps", "cosine_outcome", "load_cache", "write_analysis",
]

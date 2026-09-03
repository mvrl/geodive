"""Compare matched canonical-replay and held-out-retrain records."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from geodive.comparisons.common import ArmSpec, canonical_records, comparison_output, empty_rows
from geodive.protocol import paired_site_bootstrap
from geodive.records import CanonicalRecord, read_canonical_records, read_external_npz


def parse_tile(tile: str) -> tuple[int, int, int]:
    """Parse one z_x_y tile identifier."""
    parts = str(tile).split("_")
    if len(parts) != 3:
        raise ValueError(f"tile: expected z_x_y, got {tile!r}")
    return tuple(map(int, parts))


def build_eval_index(tiles: Iterable[str]) -> dict[int, set[tuple[int, int]]]:
    """Index evaluation tiles by zoom."""
    output: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for tile in tiles:
        zoom, x, y = parse_tile(tile); output[zoom].add((x, y))
    return dict(output)


def build_eval_ancestor_index(index: Mapping[int, set[tuple[int, int]]]) -> dict[int, set[tuple[int, int]]]:
    """Index every strict ancestor of evaluation tiles."""
    output: dict[int, set[tuple[int, int]]] = defaultdict(set)
    for eval_zoom, cells in index.items():
        for zoom in range(eval_zoom):
            shift = eval_zoom - zoom; output[zoom].update((x >> shift, y >> shift) for x, y in cells)
    return dict(output)


def footprint_relation(
    tile: tuple[int, int, int], index: Mapping[int, set[tuple[int, int]]],
    ancestors: Mapping[int, set[tuple[int, int]]] | None = None,
) -> str | None:
    """Classify exact, ancestor, or descendant overlap with evaluation answers."""
    zoom, x, y = tile; ancestor_index = build_eval_ancestor_index(index) if ancestors is None else ancestors
    if (x, y) in index.get(zoom, set()): return "exact"
    if (x, y) in ancestor_index.get(zoom, set()): return "training_tile_is_ancestor"
    for eval_zoom, cells in index.items():
        if zoom > eval_zoom and (x >> (zoom - eval_zoom), y >> (zoom - eval_zoom)) in cells:
            return "training_tile_is_descendant"
    return None


def build_heldout_pool(
    source_ids: Sequence[int], zoom: np.ndarray, x: np.ndarray, y: np.ndarray,
    eval_tiles: Sequence[str],
) -> tuple[np.ndarray, dict[str, int]]:
    """Drop training instances whose answer footprint intersects evaluation answers."""
    identifiers = np.asarray(source_ids, dtype=np.int64)
    if len(np.unique(identifiers)) != len(identifiers):
        raise ValueError("source_ids: expected unique values, got duplicates")
    index = build_eval_index(eval_tiles); ancestors = build_eval_ancestor_index(index)
    keep = np.ones(len(identifiers), dtype=np.bool_); counts: dict[str, int] = defaultdict(int)
    for row, identifier in enumerate(identifiers):
        relation = footprint_relation((int(zoom[identifier]), int(x[identifier]), int(y[identifier])), index, ancestors)
        if relation is not None: keep[row] = False; counts[relation] += 1
    return identifiers[keep], dict(sorted(counts.items()))


def _records(path: str) -> tuple[CanonicalRecord, ...]:
    try:
        current = read_canonical_records(path)
    except ValueError:
        return tuple(value.record for value in read_external_npz(path))
    output = []
    for index in range(len(current)):
        output.append(CanonicalRecord(
            query_id=int(current.columns["query"][index]), site_id=int(current.columns["site"][index]),
            seed=int(current.columns["seed"][index]), fold=int(current.columns["fold"][index]),
            method=current.method(index), requested_cap=None, realized_cap=None, visits=(),
            metrics={"reached": bool(current.columns["reached"][index]), "rank": int(current.columns["rank"][index]),
                     "budget_pct": float(current.columns["budget_pct"][index])},
        ))
    return tuple(output)


@dataclass(frozen=True)
class OverlapRequest:
    """Hold the two matched record populations."""

    canonical: tuple[CanonicalRecord, ...]
    heldout: tuple[CanonicalRecord, ...]
    parameters: Mapping[str, Any]
    pool_facts: Mapping[str, Any]


def prepare(config: Any) -> OverlapRequest:
    """Read both record artifacts before matched comparison."""
    source = Path(config.parameters["heldout_pool"])
    if not source.is_file():
        raise ValueError(f"heldout_pool: expected readable JSON, got {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    facts = payload.get("_systems_measurements_heldout_pool") if isinstance(payload, dict) else None
    if not isinstance(facts, dict):
        raise ValueError("heldout_pool: expected embedded pool facts, got missing")
    return OverlapRequest(_records(config.parameters["canonical_records"]),
                          _records(config.parameters["heldout_records"]), config.parameters, facts)


def _index(records: Sequence[CanonicalRecord]) -> dict[tuple[int, int, str, float], CanonicalRecord]:
    output = {}
    for record in records:
        pct = float(record.metrics.get("budget_pct", -1.0)); key = (record.seed, record.query_id, record.method, pct)
        if key in output: raise ValueError(f"records: expected unique matched key, got {key}")
        output[key] = record
    return output


def evaluate(request: OverlapRequest):
    """Compute paired deltas and emit both matched populations."""
    left, right = _index(request.canonical), _index(request.heldout)
    keys = sorted(set(left).intersection(right)); parameters = request.parameters
    rows = empty_rows(); arms = tuple(f"{source}:{arm}" for source in ("canonical", "heldout") for arm in parameters["arms"])
    arm_id = {arm: index for index, arm in enumerate(arms)}; deltas = {}
    for key in keys:
        seed, query, arm, pct = key
        if arm not in parameters["arms"] or pct not in parameters["budget_pcts"]: continue
        for source, record in (("canonical", left[key]), ("heldout", right[key])):
            rows["seed"].append(seed); rows["fold"].append(-1 if record.fold is None else record.fold)
            rows["query"].append(query); rows["site"].append(record.site_id); rows["arm"].append(arm_id[f"{source}:{arm}"])
            rows["budget_pct"].append(pct); rows["requested_cap"].append(-1); rows["realized_cap"].append(-1)
            rows["reached"].append(int(record.metrics["reached"])); rows["rank"].append(int(record.metrics["rank"]))
    for arm in parameters["arms"]:
        for pct in parameters["budget_pcts"]:
            matched = [(left[key], right[key]) for key in keys if key[2] == arm and np.isclose(key[3], pct)]
            if not matched: continue
            site = [pair[0].site_id for pair in matched]
            for cutoff in parameters["k_values"]:
                canonical = [pair[0].metrics["rank"] <= cutoff for pair in matched]
                heldout = [pair[1].metrics["rank"] <= cutoff for pair in matched]
                deltas[f"{arm}/{pct:g}/R@{cutoff}"] = paired_site_bootstrap(
                    site, heldout, canonical, n_boot=parameters["n_boot"], scale=100.0,
                ).as_dict()
    records = canonical_records(arms, rows)
    return comparison_output(records, preset="adapter_overlap.paper", dataset="adapter_overlap",
                             k_values=parameters["k_values"],
                             details={"paired_deltas": deltas, "heldout_pool": request.pool_facts})


PRESETS = (ArmSpec("adapter_overlap.paper", "bootstrap_seed", "matched_records", prepare, evaluate),)


__all__ = [
    "PRESETS", "build_eval_ancestor_index", "build_eval_index", "build_heldout_pool",
    "footprint_relation", "parse_tile",
]

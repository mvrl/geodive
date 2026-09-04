"""Compare matched canonical-replay and held-out-retrain records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from geodive.comparisons.registry import COMPARISON_PRESETS
from geodive.comparisons.spec import ComparisonSpec, comparison_output
from geodive.protocol import paired_site_bootstrap
from geodive.records import (
    CanonicalRecord,
    make_canonical_records,
    empty_rows,
    read_canonical_records,
    read_external_npz,
)


def _records(path: str) -> tuple[CanonicalRecord, ...]:
    try:
        current = read_canonical_records(path)
    except ValueError:
        return tuple(value.record for value in read_external_npz(path))
    output = []
    for index in range(len(current)):
        output.append(
            CanonicalRecord(
                query_id=int(current.columns["query"][index]),
                site_id=int(current.columns["site"][index]),
                seed=int(current.columns["seed"][index]),
                fold=int(current.columns["fold"][index]),
                method=current.method(index),
                requested_cap=None,
                realized_cap=None,
                visits=(),
                metrics={
                    "reached": bool(current.columns["reached"][index]),
                    "rank": int(current.columns["rank"][index]),
                    "budget_pct": float(current.columns["budget_pct"][index]),
                },
            )
        )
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
    return OverlapRequest(
        _records(config.parameters["canonical_records"]),
        _records(config.parameters["heldout_records"]),
        config.parameters,
        facts,
    )


def _index(records: Sequence[CanonicalRecord]) -> dict[tuple[int, int, str, float], CanonicalRecord]:
    output = {}
    for record in records:
        pct = record.metrics.get("budget_pct")
        if pct is None and record.requested_cap is not None:
            pct = record.requested_cap.percent
        if pct is None:
            raise ValueError("records.budget_pct: expected requested percentage, got missing")
        key = (record.seed, record.query_id, record.method, float(pct))
        if key in output:
            raise ValueError(f"records: expected unique matched key, got {key}")
        output[key] = record
    return output


def evaluate(request: OverlapRequest):
    """Compute paired deltas and emit both matched populations."""
    left, right = _index(request.canonical), _index(request.heldout)
    parameters = {
        **COMPARISON_PRESETS["adapter_overlap.paper"].defaults,
        **request.parameters,
    }
    selected_left = {
        key
        for key in left
        if key[2] in parameters["arms"] and any(np.isclose(key[3], pct) for pct in parameters["budget_pcts"])
    }
    selected_right = {
        key
        for key in right
        if key[2] in parameters["arms"] and any(np.isclose(key[3], pct) for pct in parameters["budget_pcts"])
    }
    if selected_left != selected_right:
        missing = (len(selected_left - selected_right), len(selected_right - selected_left))
        raise ValueError(
            f"records: expected equal configured cohorts, got canonical_only={missing[0]} and heldout_only={missing[1]}"
        )
    keys = sorted(selected_left)
    if not keys:
        raise ValueError("records: expected configured cohort, got empty")
    for key in keys:
        if left[key].site_id != right[key].site_id:
            raise ValueError(f"records.site: expected {left[key].site_id} for matched key, got {right[key].site_id}")
    rows = empty_rows()
    arms = tuple(f"{source}:{arm}" for source in ("canonical", "heldout") for arm in parameters["arms"])
    arm_id = {arm: index for index, arm in enumerate(arms)}
    deltas = {}
    for key in keys:
        seed, query, arm, pct = key
        for source, record in (("canonical", left[key]), ("heldout", right[key])):
            rows["seed"].append(seed)
            rows["fold"].append(-1 if record.fold is None else record.fold)
            rows["query"].append(query)
            rows["site"].append(record.site_id)
            rows["arm"].append(arm_id[f"{source}:{arm}"])
            rows["budget_pct"].append(pct)
            rows["requested_cap"].append(-1)
            rows["realized_cap"].append(-1)
            rows["reached"].append(int(record.metrics["reached"]))
            rows["rank"].append(int(record.metrics["rank"]))
    for arm in parameters["arms"]:
        for pct in parameters["budget_pcts"]:
            matched = [(left[key], right[key]) for key in keys if key[2] == arm and np.isclose(key[3], pct)]
            if not matched:
                raise ValueError(f"records: expected matched rows for arm {arm!r} at budget_pct {pct:g}, got 0")
            site = [pair[0].site_id for pair in matched]
            for cutoff in parameters["k_values"]:
                canonical = [pair[0].metrics["rank"] <= cutoff for pair in matched]
                heldout = [pair[1].metrics["rank"] <= cutoff for pair in matched]
                deltas[f"{arm}/{pct:g}/R@{cutoff}"] = paired_site_bootstrap(
                    site,
                    heldout,
                    canonical,
                    n_boot=parameters["n_boot"],
                    seed=int(parameters["bootstrap_seed"]),
                    scale=100.0,
                ).as_dict()
    records = make_canonical_records(arms, rows)
    return comparison_output(
        records,
        preset="adapter_overlap.paper",
        dataset="adapter_overlap",
        k_values=parameters["k_values"],
        details={"paired_deltas": deltas, "heldout_pool": request.pool_facts},
    )


PRESETS = (ComparisonSpec("adapter_overlap.paper", "bootstrap_seed", "matched_records", prepare, evaluate),)


__all__ = ["PRESETS"]

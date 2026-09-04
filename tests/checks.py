"""Provide the test-only record, cell, selection, and numeric checks."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geodive.bounds.bundle import HeadRecord, read_head_bundle
from geodive.io import atomic_write
from geodive.records import read_canonical_records
from geodive.publication.references.cells import cells, display_equal, load_json, table
from geodive.publication.references.profiles import (
    router_reference_record_key,
    router_profile_reference,
)


@dataclass(frozen=True)
class ComparableRecords:
    """Store normalized columns used by the descent record checks."""

    arm: np.ndarray
    seed: np.ndarray
    query: np.ndarray
    budget: np.ndarray
    reached: np.ndarray
    rank: np.ndarray
    realized_cap: np.ndarray
    tau: np.ndarray
    ranker: np.ndarray


def _decode(values: np.ndarray) -> np.ndarray:
    return np.asarray([value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values])


def current_records(path: str | Path) -> ComparableRecords:
    """Read records written by the lean record contract."""
    records = read_canonical_records(path)
    columns = records.columns
    arm = np.asarray(records.arms)[np.asarray(columns["arm"], dtype=np.int64)]
    count = len(records)
    tau = np.asarray(columns.get("tau", np.full(count, np.nan)), dtype=np.float64)
    ranker = _decode(np.asarray(columns.get("ranker", np.full(count, ""))))
    return ComparableRecords(
        arm,
        np.asarray(columns["seed"], np.int64),
        np.asarray(columns["query"], np.int64),
        np.asarray(columns["budget_pct"], np.float64),
        np.asarray(columns["reached"], np.int8),
        np.asarray(columns["rank"], np.int64),
        np.asarray(columns["realized_cap"], np.int64),
        tau,
        ranker,
    )


def reference_records(path: str | Path) -> ComparableRecords:
    """Read records written by the reference producer contract."""
    with np.load(Path(path), allow_pickle=False) as archive:
        arm = _decode(np.asarray(archive["arms"]))[np.asarray(archive["arm"], dtype=np.int64)]
        count = len(arm)
        budget = np.asarray(archive["pct"], np.float64) if "pct" in archive.files else np.full(count, np.nan)
        if "enc" not in archive.files:
            raise ValueError(f"reference records: expected enc column, got {sorted(archive.files)}")
        cap = np.asarray(archive["enc"], np.int64)
        tau = np.asarray(archive["margin"], np.float64) if "margin" in archive.files else np.full(count, np.nan)
        rank_name = "rank" if "rank" in archive.files else "plain_rank"
        ranker = _decode(np.asarray(archive["ranker"])) if "ranker" in archive.files else np.full(count, "")
        return ComparableRecords(
            arm,
            np.asarray(archive["seed"], np.int64),
            np.asarray(archive["query"], np.int64),
            budget,
            np.asarray(archive["reached"], np.int8),
            np.asarray(archive[rank_name], np.int64),
            cap,
            tau,
            ranker,
        )


def _budget_key(value: float) -> float | None:
    return None if not np.isfinite(value) else round(float(value), 8)


def _key(records: ComparableRecords, index: int) -> tuple[int, int, str, float | None, str]:
    return (
        int(records.seed[index]),
        int(records.query[index]),
        str(records.arm[index]),
        _budget_key(float(records.budget[index])),
        str(records.ranker[index]),
    )


def _index(records: ComparableRecords) -> dict[tuple[int, int, str, float | None, str], int]:
    output = {}
    for position in range(len(records.arm)):
        key = _key(records, position)
        if key in output:
            raise ValueError(f"records: expected unique seed-query-arm-budget-ranker key, got {key}")
        output[key] = position
    return output


def _mismatch(
    actual: ComparableRecords,
    left: int,
    reference: ComparableRecords,
    right: int,
) -> tuple[bool, dict[str, Any]]:
    reach = int(actual.reached[left]) == int(reference.reached[right])
    rank = int(actual.rank[left]) == int(reference.rank[right])
    cap = int(actual.realized_cap[left]) == int(reference.realized_cap[right])
    row = {
        "actual": {
            "reached": int(actual.reached[left]),
            "rank": int(actual.rank[left]),
            "cap": int(actual.realized_cap[left]),
        },
        "reference": {
            "reached": int(reference.reached[right]),
            "rank": int(reference.rank[right]),
            "cap": int(reference.realized_cap[right]),
        },
    }
    return reach and rank and cap, {"reach": reach, "rank": rank, "cap": cap, **row}


def record_check(
    actual: ComparableRecords,
    references: Mapping[str, ComparableRecords],
    select: Callable[[str, float | None], str],
) -> dict[str, Any]:
    """Compare each actual row against its profile-selected record source."""
    indices = {name: _index(records) for name, records in references.items()}
    exact = reach_matches = rank_matches = cap_matches = mismatch_count = 0
    mismatches, missing, groups = [], [], {}
    for position in range(len(actual.arm)):
        key = _key(actual, position)
        source = select(key[2], key[3])
        group = (key[2], key[3], key[4])
        counts = groups.setdefault(group, {"total": 0, "differing": 0})
        counts["total"] += 1
        if source not in indices or key not in indices[source]:
            missing.append([*key, source])
            counts["differing"] += 1
            continue
        reference, other = references[source], indices[source][key]
        matched, row = _mismatch(actual, position, reference, other)
        reach_matches += int(row["reach"])
        rank_matches += int(row["rank"])
        cap_matches += int(row["cap"])
        exact += int(row["reach"] and row["rank"])
        if not matched:
            mismatch_count += 1
            counts["differing"] += 1
            if len(mismatches) < 100:
                mismatches.append(
                    {"key": list(key), "source": source, "actual": row["actual"], "reference": row["reference"]}
                )
    by_cell = {"|".join(map(str, key)): value for key, value in groups.items()}
    eligible = (
        bool(mismatch_count)
        and not missing
        and all(cell["differing"] / cell["total"] <= 0.0001 for cell in groups.values())
    )
    passed = len(actual.arm) > 0 and exact == len(actual.arm) and not missing and not mismatch_count
    return {
        "expected": len(actual.arm),
        "compared": len(actual.arm) - len(missing),
        "exact": exact,
        "reach_matches": reach_matches,
        "rank_matches": rank_matches,
        "cap_matches": cap_matches,
        "missing": missing,
        "mismatch_count": mismatch_count,
        "mismatch_examples": mismatches,
        "by_cell": by_cell,
        "boundary_eligible": eligible,
        "status": "pass" if passed else "fail",
    }


def _head_index(records: Sequence[HeadRecord]) -> dict[tuple[int, int, str], HeadRecord]:
    output = {}
    for record in records:
        key = (record.seed, record.fold, record.arm)
        if key in output:
            raise ValueError(f"heads: expected unique seed-fold-arm key, got {key}")
        output[key] = record
    return output


def compare_head_records(
    actual: Sequence[HeadRecord],
    reference_bundle: str | Path,
    arms: Sequence[str],
) -> dict[str, Any]:
    """Compare fitted states to a bundle tensor by tensor."""
    left = _head_index([record for record in actual if record.arm in arms])
    bundle = read_head_bundle(reference_bundle)
    right = _head_index([record for record in bundle.heads if record.arm in arms])
    cells, overall_exact, overall_max, compared = [], True, 0.0, 0
    for key in sorted(set(left).union(right)):
        record, expected = left.get(key), right.get(key)
        if record is None or expected is None:
            missing = "actual" if record is None else "reference"
            cells.append({"key": list(key), "status": f"missing_{missing}"})
            overall_exact = False
            continue
        compared += 1
        names, exact, maximum = sorted(set(record.state_dict).union(expected.state_dict)), True, 0.0
        for name in names:
            if name not in record.state_dict or name not in expected.state_dict:
                exact, maximum = False, math.inf
                break
            left_value, right_value = record.state_dict[name], expected.state_dict[name]
            exact &= torch.equal(left_value, right_value)
            maximum = max(maximum, float((left_value.double() - right_value.double()).abs().max().item()))
        cells.append({"key": list(key), "bit_exact": exact, "max_abs_weight_diff": maximum})
        overall_exact &= exact
        overall_max = max(overall_max, maximum)
    passed = compared > 0 and overall_exact
    return {
        "compared": compared,
        "bit_exact": passed,
        "status": "pass" if passed else "fail",
        "max_abs_weight_diff": overall_max,
        "cells": cells,
    }


def _boundary_count(records: Mapping[str, Any], key: tuple[str, str]) -> Mapping[str, int]:
    prefix = f"{key[0]}|{key[1]}|"
    selected = [value for name, value in records.get("by_cell", {}).items() if name.startswith(prefix)]
    return {"differing": sum(cell["differing"] for cell in selected), "total": sum(cell["total"] for cell in selected)}


def cell_check(
    actual: Mapping[str, Any],
    reference: Mapping[str, Any],
    decimals: int,
    records: Mapping[str, Any] | None = None,
    allow_boundary: bool = False,
) -> dict[str, Any]:
    """Compare reported retrieval cells under the display-boundary policy."""
    actual_cells, reference_cells = cells(table(actual)), cells(table(reference))
    compared, matches, mismatches, boundaries = 0, 0, [], []
    for key in sorted(set(actual_cells).union(reference_cells)):
        cell, expected_cell = actual_cells.get(key), reference_cells.get(key)
        if cell is None or expected_cell is None:
            mismatches.append(
                {
                    "arm": key[0],
                    "budget": key[1],
                    "metric": None,
                    "actual": cell,
                    "reference": expected_cell,
                    "differing": 0,
                    "total": 0,
                }
            )
            continue
        metrics = [name for name in ("reach", "R@1", "R@5", "R@10") if name in cell or name in expected_cell]
        for metric in metrics:
            actual_value, expected = cell.get(metric), expected_cell.get(metric)
            if actual_value is None or expected is None:
                mismatches.append(
                    {
                        "arm": key[0],
                        "budget": key[1],
                        "metric": metric,
                        "actual": actual_value,
                        "reference": expected,
                        "differing": 0,
                        "total": 0,
                    }
                )
                continue
            compared += 1
            if display_equal(actual_value, expected, decimals):
                matches += 1
                continue
            count = _boundary_count(records or {}, key)
            unit = 10.0**-decimals
            delta = abs(round(float(actual_value), decimals) - round(float(expected), decimals))
            eligible = (
                allow_boundary
                and count["total"] > 0
                and count["differing"] / count["total"] <= 0.0001
                and math.isclose(delta, unit, abs_tol=unit * 1e-6)
            )
            row = {
                "arm": key[0],
                "budget": key[1],
                "metric": metric,
                "actual": actual_value,
                "reference": expected,
                **count,
            }
            (boundaries if eligible else mismatches).append(row)
    passed = compared > 0 and not mismatches and matches + len(boundaries) == compared
    return {
        "compared": compared,
        "matches": matches,
        "boundary_matches": boundaries,
        "mismatches": mismatches,
        "status": "pass" if passed else "fail",
    }


def _selection(summary: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    metrics = summary.get("metrics")
    value = metrics.get("selection") if isinstance(metrics, Mapping) else summary.get("selection", [])
    return value if isinstance(value, Sequence) else []


def selection_check(actual: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, Any]:
    """Compare selected adaptive thresholds exactly."""

    def indexed(summary):
        return {(int(row["seed"]), int(row["fold"]), str(row["arm"])): row for row in _selection(summary)}

    left, right, mismatches, compared, matches = indexed(actual), indexed(reference), [], 0, 0
    if not left and not right:
        return {"compared": 0, "matches": 0, "mismatches": [], "status": "not_applicable"}
    for key in sorted(set(left).union(right)):
        row, expected = left.get(key), right.get(key)
        actual_tau = None if row is None else row.get("tau")
        expected_tau = None if expected is None else expected.get("tau", expected.get("margin"))
        if actual_tau is None or expected_tau is None:
            mismatches.append({"key": list(key), "actual": actual_tau, "reference": expected_tau})
            continue
        compared += 1
        if float(actual_tau) == float(expected_tau):
            matches += 1
        else:
            mismatches.append({"key": list(key), "actual": actual_tau, "reference": expected_tau})
    passed = compared > 0 and not mismatches and matches == compared
    return {"compared": compared, "matches": matches, "mismatches": mismatches, "status": "pass" if passed else "fail"}


def _record_references(
    actual_records: str | Path,
    reference_records_path: str | Path,
    tdm_records: str | Path | None,
):
    references = {
        "actual_records": current_records(actual_records),
        "router_records": reference_records(reference_records_path),
    }
    if tdm_records is not None:
        references["tdm_records"] = reference_records(tdm_records)
    return references


def compare_numbers(
    actual_summary: str | Path,
    actual_records: str | Path,
    reference_summary: str | Path,
    reference_records: str | Path,
    *,
    output: str | Path | None = None,
    display_decimals: int = 2,
    profile: str | None = None,
    tdm_reference: str | Path | None = None,
    tdm_records: str | Path | None = None,
) -> dict[str, Any]:
    """Compare exact record endpoints and display-precision table cells."""
    actual_json, reference_json = load_json(actual_summary), load_json(reference_summary)
    references = _record_references(actual_records, reference_records, tdm_records)
    selected_profile = profile or "submitted"

    def select(arm: str, budget: str) -> str:
        if profile is None:
            return "router_records"
        return router_reference_record_key(selected_profile, arm, budget)

    records = record_check(references["actual_records"], references, select)
    profile_result = None
    cell_reference, selection_reference = reference_json, reference_json
    if profile is not None:
        if tdm_reference is None:
            raise ValueError("tdm_reference: expected submitted verification JSON, got None")
        profile_result = router_profile_reference(
            profile,
            actual_json,
            reference_json,
            load_json(tdm_reference),
            display_decimals=display_decimals,
        )
        cell_reference = {"table": profile_result["table"]}
        if profile == "camera_ready":
            selection_reference = actual_json
    cell_result = cell_check(
        actual_json,
        cell_reference,
        display_decimals,
        records,
        allow_boundary=profile == "submitted",
    )
    records_ok = records["status"] == "pass" or (
        profile == "submitted"
        and records["boundary_eligible"]
        and bool(cell_result["boundary_matches"])
        and cell_result["status"] == "pass"
    )
    selection = selection_check(actual_json, selection_reference)
    selection_ok = selection["status"] in {"pass", "not_applicable"}
    topology_ok = profile != "camera_ready" or not any(
        row.get("status") == "missing" for row in profile_result["differences_from_submitted"]
    )
    passed = records_ok and cell_result["status"] == "pass" and selection_ok and topology_ok
    report = {
        "schema_version": 1,
        "status": "pass" if passed else "fail",
        "records": records,
        "cells": cell_result,
        "selection": selection,
    }
    if profile_result is not None:
        report.update(
            {
                "profile": profile_result["profile"],
                "source_map": profile_result["source_map"],
                "differences_from_submitted": profile_result["differences_from_submitted"],
            }
        )
    if output is not None:
        atomic_write(output, report, kind="json", mode="replace")
    return report


__all__ = [
    "ComparableRecords",
    "cell_check",
    "compare_head_records",
    "compare_numbers",
    "current_records",
    "record_check",
    "reference_records",
    "selection_check",
]

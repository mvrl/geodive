"""Compare descent records, table cells, and fitted head states."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import torch

from geodive.bounds.bundle import HeadRecord, read_head_bundle
from geodive.io import atomic_write
from geodive.records import read_canonical_records


@dataclass(frozen=True)
class ComparableRecords:
    """Store normalized columns used by the descent numbers gate."""

    arm: np.ndarray
    seed: np.ndarray
    query: np.ndarray
    budget: np.ndarray
    reached: np.ndarray
    rank: np.ndarray
    realized_cap: np.ndarray
    tau: np.ndarray
    ranker: np.ndarray


ROUTER_PROFILE_SOURCES = MappingProxyType({
    "submitted": (
        ("*", "*", "router_summary"),
        ("tdm", "5.0", "image.tdm_paper"),
        ("tdm", "10.0", "image.tdm_paper"),
        ("tdm", "25.0", "image.tdm_paper"),
    ),
    "camera_ready": (("*", "*", "lean_summary"),),
})

OTM_PROFILE_SOURCES = MappingProxyType({
    "submitted": (
        ("otm_r0", "results_pull/policy_fullgrid/otm_fullgrid.records.npz",
         "cpu_seed0_fold0", 239, 15_248, 0.7345225603357832),
        ("otm_r1", "results_pull/policy_fullgrid/otm_fullgrid.records.npz",
         "cpu_seed0_fold0", 522, 15_248, 3.252885624344181),
        ("otm_r2", "results_pull/policy_fullgrid/otm_fullgrid.records.npz",
         "cpu_seed0_fold0", 524, 15_248, 3.1479538300105006),
        ("otm_r3", "results_pull/policy_fullgrid/otm_fullgrid.records.npz",
         "cpu_seed0_fold0", 571, 15_248, 2.8331584470094526),
    ),
    "camera_ready": (("*", "lean_records", "current_exact", 0, -1, 0.0),),
})


def otm_profile_gate(
    profile: str, observations: Mapping[str, Mapping[str, int | float]],
) -> dict[str, Any]:
    """Apply the bounded OTM CPU-reference policy for one numeric profile."""
    if profile not in OTM_PROFILE_SOURCES:
        raise ValueError(f"profile: expected submitted or camera_ready, got {profile!r}")
    limits = OTM_PROFILE_SOURCES[profile]
    if profile == "camera_ready":
        arms = tuple(observations)
        if not arms:
            raise ValueError("observations: expected non-empty OTM rows, got empty")
        limits = tuple((arm, "lean_records", "current_exact", 0, -1, 0.0) for arm in arms)
    rows = []
    for arm, source, basis, allowed_differing, expected_total, allowed_delta in limits:
        values = observations.get(arm)
        total = None if values is None else int(values.get("total", -1))
        differing = None if values is None else int(values.get("differing", -1))
        delta = None if values is None else float(values.get("max_cell_delta", math.inf))
        total_ok = expected_total < 0 or total == expected_total
        passed = values is not None and total_ok and differing <= allowed_differing and delta <= allowed_delta
        rows.append({
            "arm": arm, "source": source, "basis": basis,
            "total": total, "differing": differing,
            "max_cell_delta": delta, "allowed_differing": allowed_differing,
            "expected_total": expected_total, "allowed_cell_delta": allowed_delta,
            "status": "pass" if passed else "fail",
        })
    return {"profile": profile, "status": "pass" if all(row["status"] == "pass" for row in rows) else "fail",
            "source_map": rows}


def _decode_arms(values: np.ndarray) -> np.ndarray:
    return np.asarray([
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ])


def _current_records(path: str | Path) -> ComparableRecords:
    records = read_canonical_records(path)
    columns = records.columns
    arm_names = np.asarray(records.arms)
    arm = arm_names[np.asarray(columns["arm"], dtype=np.int64)]
    count = len(records)
    tau = np.asarray(columns.get("tau", np.full(count, np.nan)), dtype=np.float64)
    ranker = _decode_arms(np.asarray(columns.get("ranker", np.full(count, ""))))
    return ComparableRecords(
        arm, np.asarray(columns["seed"], np.int64), np.asarray(columns["query"], np.int64),
        np.asarray(columns["budget_pct"], np.float64), np.asarray(columns["reached"], np.int8),
        np.asarray(columns["rank"], np.int64), np.asarray(columns["realized_cap"], np.int64), tau,
        ranker,
    )


def _reference_records(path: str | Path) -> ComparableRecords:
    with np.load(Path(path), allow_pickle=False) as archive:
        arms = _decode_arms(np.asarray(archive["arms"]))
        arm = arms[np.asarray(archive["arm"], dtype=np.int64)]
        count = len(arm)
        budget = np.asarray(archive["pct"], np.float64) if "pct" in archive.files else np.full(count, np.nan)
        cap_key = "enc" if "enc" in archive.files else None
        cap = np.asarray(archive[cap_key], np.int64) if cap_key else np.full(count, -1, np.int64)
        tau = np.asarray(archive["margin"], np.float64) if "margin" in archive.files else np.full(count, np.nan)
        rank_key = "rank" if "rank" in archive.files else "plain_rank"
        ranker = _decode_arms(np.asarray(archive["ranker"])) if "ranker" in archive.files else np.full(count, "")
        return ComparableRecords(
            arm, np.asarray(archive["seed"], np.int64), np.asarray(archive["query"], np.int64),
            budget, np.asarray(archive["reached"], np.int8),
            np.asarray(archive[rank_key], np.int64), cap, tau, ranker,
        )


def _budget_key(value: float) -> float | None:
    return None if not np.isfinite(value) else round(float(value), 8)


def _record_key(records: ComparableRecords, index: int) -> tuple[int, int, str, float | None, str]:
    return (
        int(records.seed[index]), int(records.query[index]), str(records.arm[index]),
        _budget_key(float(records.budget[index])), str(records.ranker[index]),
    )


def _record_index(records: ComparableRecords) -> dict[tuple[int, int, str, float | None, str], int]:
    output = {}
    for index in range(len(records.arm)):
        key = _record_key(records, index)
        if key in output:
            raise ValueError(f"records: expected unique seed-query-arm-budget-ranker key, got {key}")
        output[key] = index
    return output


def _record_gate(lean: ComparableRecords, reference: ComparableRecords) -> dict[str, Any]:
    reference_index = _record_index(reference)
    exact, reach_matches, rank_matches, cap_matches, mismatch_count = 0, 0, 0, 0, 0
    mismatches, missing, groups = [], [], {}
    for index in range(len(lean.arm)):
        key = _record_key(lean, index)
        group = (key[2], key[3], key[4])
        counts = groups.setdefault(group, {"total": 0, "differing": 0})
        counts["total"] += 1
        if key not in reference_index:
            missing.append(list(key))
            counts["differing"] += 1
            continue
        other = reference_index[key]
        reach_ok = int(lean.reached[index]) == int(reference.reached[other])
        rank_ok = int(lean.rank[index]) == int(reference.rank[other])
        cap_ok = int(reference.realized_cap[other]) < 0 or int(lean.realized_cap[index]) == int(reference.realized_cap[other])
        reach_matches += int(reach_ok)
        rank_matches += int(rank_ok)
        cap_matches += int(cap_ok)
        exact += int(reach_ok and rank_ok)
        if not reach_ok or not rank_ok or not cap_ok:
            mismatch_count += 1
            counts["differing"] += 1
            if len(mismatches) < 100:
                mismatches.append({
                    "key": list(key),
                    "lean": {"reached": int(lean.reached[index]), "rank": int(lean.rank[index]), "cap": int(lean.realized_cap[index])},
                    "reference": {"reached": int(reference.reached[other]), "rank": int(reference.rank[other]), "cap": int(reference.realized_cap[other])},
                })
    compared = len(lean.arm) - len(missing)
    by_cell = {"|".join(map(str, key)): value for key, value in groups.items()}
    eligible = bool(mismatch_count) and not missing and all(
        cell["differing"] / cell["total"] <= 0.0001 for cell in groups.values()
    )
    return {
        "expected": len(lean.arm), "compared": compared, "exact": exact,
        "reach_matches": reach_matches, "rank_matches": rank_matches,
        "cap_matches": cap_matches, "missing": missing, "mismatch_count": mismatch_count,
        "mismatch_examples": mismatches,
        "by_cell": by_cell, "boundary_eligible": eligible,
        "status": "pass" if exact == len(lean.arm) and not missing and not mismatch_count else "fail",
    }


def _load_json(path: str | Path) -> Mapping[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"summary: expected readable JSON, got {path}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"summary: expected mapping, got {type(value).__name__}")
    return value


def _table(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    metrics = summary.get("metrics")
    value = metrics.get("table") if isinstance(metrics, Mapping) else summary.get("table")
    if not isinstance(value, Mapping):
        raise ValueError("summary.table: expected mapping, got missing")
    return value


def _cells(table: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    output = {}
    for arm, values in table.items():
        if not isinstance(values, Mapping):
            raise ValueError(f"table.{arm}: expected mapping, got {type(values).__name__}")
        if "reach" in values:
            output[(str(arm), "adaptive")] = values
            continue
        for budget, cell in values.items():
            if not isinstance(cell, Mapping):
                raise ValueError(f"table.{arm}.{budget}: expected mapping, got {type(cell).__name__}")
            output[(str(arm), str(budget))] = cell
    return output


def _display_equal(left: Any, right: Any, decimals: int) -> bool:
    try:
        return round(float(left), decimals) == round(float(right), decimals)
    except (TypeError, ValueError):
        return left == right


def _boundary_count(records: Mapping[str, Any], key: tuple[str, str]) -> Mapping[str, int]:
    prefix = f"{key[0]}|{key[1]}|"
    cells = [value for name, value in records.get("by_cell", {}).items() if name.startswith(prefix)]
    return {"differing": sum(cell["differing"] for cell in cells),
            "total": sum(cell["total"] for cell in cells)}


def _cell_gate(
    lean: Mapping[str, Any], reference: Mapping[str, Any], decimals: int,
    records: Mapping[str, Any] | None = None, allow_boundary: bool = False,
) -> dict[str, Any]:
    lean_cells, reference_cells = _cells(_table(lean)), _cells(_table(reference))
    compared, matches, mismatches, boundaries = 0, 0, [], []
    for key, cell in lean_cells.items():
        reference_cell = reference_cells.get(key)
        metrics = [name for name in ("reach", "R@1", "R@5", "R@10") if name in cell]
        for metric in metrics:
            compared += 1
            expected = None if reference_cell is None else reference_cell.get(metric)
            if expected is not None and _display_equal(cell[metric], expected, decimals):
                matches += 1
            else:
                count = _boundary_count(records or {}, key)
                unit = 10.0 ** -decimals
                delta = math.inf if expected is None else abs(
                    round(float(cell[metric]), decimals) - round(float(expected), decimals)
                )
                eligible = (allow_boundary and count["total"] > 0 and
                            count["differing"] / count["total"] <= 0.0001 and
                            math.isclose(delta, unit, abs_tol=unit * 1e-6))
                row = {"arm": key[0], "budget": key[1], "metric": metric,
                       "lean": cell[metric], "reference": expected, **count}
                (boundaries if eligible else mismatches).append(row)
    passed = matches + len(boundaries) == compared
    return {"compared": compared, "matches": matches, "boundary_matches": boundaries,
            "mismatches": mismatches, "status": "pass" if passed else "fail"}


def _tdm_cells(verification: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    try:
        fixed = verification["full_precision_cells"]["fixed"]
    except (KeyError, TypeError) as exc:
        raise ValueError("tdm_verification: expected full_precision_cells.fixed, got missing") from exc
    output = {}
    for budget, cell in fixed.items():
        if not isinstance(cell, Mapping):
            raise ValueError(f"tdm_verification.{budget}: expected mapping, got {type(cell).__name__}")
        output[str(budget)] = {
            metric: float(values["percent_float64"])
            for metric, values in cell.items()
            if metric in {"reach", "R@1", "R@5", "R@10"}
        }
    return output


def _submitted_table(
    router_summary: Mapping[str, Any], tdm_verification: Mapping[str, Any],
) -> dict[str, Any]:
    table = deepcopy(dict(_table(router_summary)))
    fixed = _tdm_cells(tdm_verification)
    if "tdm" not in table:
        raise ValueError("router_summary.table.tdm: expected mapping, got missing")
    for arm, budget, source in ROUTER_PROFILE_SOURCES["submitted"]:
        if source == "image.tdm_paper":
            table[arm][budget] = {**table[arm].get(budget, {}), **fixed[budget]}
    return table


def _cell_movements(
    current: Mapping[str, Any], submitted: Mapping[str, Any], decimals: int,
) -> list[dict[str, Any]]:
    left, right = _cells(current), _cells(submitted)
    output = []
    for key, cell in left.items():
        expected = right.get(key, {})
        for metric in ("reach", "R@1", "R@5", "R@10"):
            if metric not in cell or metric not in expected:
                continue
            if not _display_equal(cell[metric], expected[metric], decimals):
                output.append({
                    "arm": key[0], "budget": key[1], "metric": metric,
                    "submitted": expected[metric], "camera_ready": cell[metric],
                    "difference": float(cell[metric]) - float(expected[metric]),
                })
    return output


def router_profile_reference(
    profile: str,
    lean_summary: Mapping[str, Any],
    router_summary: Mapping[str, Any],
    tdm_verification: Mapping[str, Any],
    *,
    display_decimals: int = 2,
) -> dict[str, Any]:
    """Resolve router cells and report movement from the submitted basis."""
    if profile not in ROUTER_PROFILE_SOURCES:
        raise ValueError(f"profile: expected submitted or camera_ready, got {profile!r}")
    submitted = _submitted_table(router_summary, tdm_verification)
    selected = submitted if profile == "submitted" else deepcopy(dict(_table(lean_summary)))
    source_map = [
        {"arm": arm, "budget": budget, "source": source}
        for arm, budget, source in ROUTER_PROFILE_SOURCES[profile]
    ]
    return {
        "profile": profile,
        "table": selected,
        "source_map": source_map,
        "differences_from_submitted": _cell_movements(
            _table(lean_summary), submitted, display_decimals
        ),
    }


def _selection(summary: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    metrics = summary.get("metrics")
    value = metrics.get("selection") if isinstance(metrics, Mapping) else summary.get("selection", [])
    return value if isinstance(value, Sequence) else []


def _selection_gate(lean: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, Any]:
    def indexed(summary):
        return {(int(row["seed"]), int(row["fold"]), str(row["arm"])): row for row in _selection(summary)}

    left, right, mismatches = indexed(lean), indexed(reference), []
    for key, row in left.items():
        expected = right.get(key)
        expected_tau = None if expected is None else expected.get("tau", expected.get("margin"))
        if expected_tau is None or not math.isclose(float(row["tau"]), float(expected_tau), abs_tol=1e-12):
            mismatches.append({"key": list(key), "lean": row["tau"], "reference": expected_tau})
    return {"compared": len(left), "matches": len(left) - len(mismatches),
            "mismatches": mismatches, "status": "pass" if not mismatches else "fail"}


def compare_numbers(
    lean_summary: str | Path, lean_records: str | Path,
    reference_summary: str | Path, reference_records: str | Path, *,
    output: str | Path | None = None, display_decimals: int = 2,
    profile: str | None = None, tdm_reference: str | Path | None = None,
) -> dict[str, Any]:
    """Compare exact record endpoints and display-precision table cells."""
    lean_json, reference_json = _load_json(lean_summary), _load_json(reference_summary)
    records = _record_gate(_current_records(lean_records), _reference_records(reference_records))
    profile_result = None
    cell_reference, selection_reference = reference_json, reference_json
    if profile is not None:
        if tdm_reference is None:
            raise ValueError("tdm_reference: expected submitted verification JSON, got None")
        profile_result = router_profile_reference(
            profile, lean_json, reference_json, _load_json(tdm_reference),
            display_decimals=display_decimals,
        )
        cell_reference = {"table": profile_result["table"]}
        if profile == "camera_ready":
            selection_reference = lean_json
    cells = _cell_gate(lean_json, cell_reference, display_decimals, records,
                       allow_boundary=profile == "submitted")
    selection = _selection_gate(lean_json, selection_reference)
    records_ok = records["status"] == "pass" or (
        profile == "submitted" and records["boundary_eligible"] and
        bool(cells["boundary_matches"]) and cells["status"] == "pass"
    )
    report = {
        "schema_version": 1, "status": "pass" if records_ok and cells["status"] == selection["status"] == "pass" else "fail",
        "records": records, "cells": cells, "selection": selection,
    }
    if profile_result is not None:
        report.update({
            "profile": profile_result["profile"],
            "source_map": profile_result["source_map"],
            "differences_from_submitted": profile_result["differences_from_submitted"],
        })
    if output is not None:
        atomic_write(output, report, kind="json", mode="replace")
    return report


def _head_index(records: Sequence[HeadRecord]) -> dict[tuple[int, int, str], HeadRecord]:
    output = {}
    for record in records:
        key = (record.seed, record.fold, record.arm)
        if key in output:
            raise ValueError(f"heads: expected unique seed-fold-arm key, got {key}")
        output[key] = record
    return output


def compare_head_records(
    lean: Sequence[HeadRecord], reference_bundle: str | Path, arms: Sequence[str],
) -> dict[str, Any]:
    """Compare fitted states to a bundle tensor by tensor."""
    left = _head_index([record for record in lean if record.arm in arms])
    right_bundle = read_head_bundle(reference_bundle)
    right = _head_index([record for record in right_bundle.heads if record.arm in arms])
    cells, overall_exact, overall_max = [], True, 0.0
    for key, record in left.items():
        expected = right.get(key)
        if expected is None:
            cells.append({"key": list(key), "status": "missing"})
            overall_exact = False
            continue
        names = sorted(set(record.state_dict).union(expected.state_dict))
        exact, maximum = True, 0.0
        for name in names:
            if name not in record.state_dict or name not in expected.state_dict:
                exact, maximum = False, math.inf
                break
            a, b = record.state_dict[name], expected.state_dict[name]
            exact &= torch.equal(a, b)
            maximum = max(maximum, float((a.double() - b.double()).abs().max().item()))
        cells.append({"key": list(key), "bit_exact": exact, "max_abs_weight_diff": maximum})
        overall_exact &= exact
        overall_max = max(overall_max, maximum)
    return {"compared": len(cells), "bit_exact": overall_exact,
            "max_abs_weight_diff": overall_max, "cells": cells}


def _rerank_value_checks(
    rows: list[dict[str, Any]], name: str, actual: Mapping[str, Any],
    expected: Mapping[str, Any], metrics: Sequence[str], decimals: int = 2,
) -> None:
    for metric in metrics:
        left, right = actual.get(metric), expected.get(metric)
        match = left is not None and right is not None and _display_equal(left, right, decimals)
        rows.append({"name": name, "metric": metric, "actual": left,
                     "expected": right, "match": match})


def _rerank_paired_checks(
    rows: list[dict[str, Any]], name: str, actual: Mapping[str, Any],
    expected: Mapping[str, Any], k_values: Sequence[int],
) -> None:
    for k in k_values:
        key = f"R@{k}"
        _rerank_value_checks(
            rows, f"{name}.{key}", actual.get(key, {}), expected.get(key, {}),
            ("a", "b", "delta", "ci_lo", "ci_hi", "win_rate"), 3,
        )


def _rerank_universe_checks(rows, metrics, reference_root: Path) -> None:
    reference = _load_json(reference_root / "exhaustive_maxsim.json")
    mapping = {
        "cosine": "exhaustive_cosine_warm_index",
        "full_gallery": "exhaustive_maxsim",
        "cosine_top_200": "warm_cosine_top200_then_maxsim",
    }
    for current, old in mapping.items():
        _rerank_value_checks(
            rows, f"universes.{current}", metrics.get(current, {}),
            reference.get(old, {}), ("R@1", "R@5", "R@10"),
        )


def _rerank_fixed_checks(rows, fixed, reference_root: Path) -> None:
    canonical = _load_json(reference_root / "rerank_canonical.json")
    for pct in ("5.0", "10.0", "15.0", "25.0"):
        cell = fixed.get("sizeaware", {}).get(pct, {})
        for scorer in ("plain", "maxsim"):
            _rerank_value_checks(
                rows, f"fixed.sizeaware.{pct}.{scorer}", cell.get(scorer, {}),
                canonical.get("table", {}).get(scorer, {}).get(pct, {}),
                ("reach", "R@1", "R@5", "R@10", "n"),
            )
        _rerank_paired_checks(
            rows, f"fixed.sizeaware.{pct}.paired",
            cell.get("paired_maxsim_vs_plain", {}),
            canonical.get("paired_maxsim_vs_plain", {}).get(pct, {}), (1, 5, 10),
        )
    for scorer, filename in (("plain", "rerank_plain.json"), ("maxsim", "rerank_maxsim.json")):
        reference = _load_json(reference_root / filename).get("table", {})
        for arm, values in reference.items():
            for pct, expected in values.items():
                current = fixed.get(arm, {}).get(pct, {})
                _rerank_value_checks(
                    rows, f"fixed.{arm}.{pct}.{scorer}", current.get(scorer, {}),
                    expected, ("reach", "R@1", "R@5", "R@10", "n"),
                )


def _rerank_curve_checks(rows, fixed, reference_root: Path) -> None:
    all_arms = _load_json(reference_root / "rerank_all_arms/summary.json").get("table", {})
    for arm, values in all_arms.items():
        for pct, expected in values.items():
            current = fixed.get(arm, {}).get(pct, {})
            for scorer in ("plain", "maxsim"):
                _rerank_value_checks(
                    rows, f"curve.{arm}.{pct}.{scorer}", current.get(scorer, {}),
                    expected.get(scorer, {}), ("reach", "R@1", "R@5", "R@10", "n"),
                )
    lowhigh = _load_json(reference_root / "rerank_lowhigh_maxsim_cells.json").get("table", {})
    for pct, expected in lowhigh.items():
        current = fixed.get("sizeaware", {}).get(pct)
        if current is not None:
            _rerank_value_checks(
                rows, f"lowhigh.sizeaware.{pct}", current.get("maxsim", {}),
                expected.get("maxsim", {}), ("R@1", "R@5", "R@10", "n"),
            )
    budget = _load_json(reference_root / "budget_sweep.json").get("table", {}).get("sizeaware", {})
    for pct in ("5.0", "6.0", "7.0", "8.0", "9.0", "10.0"):
        _rerank_value_checks(
            rows, f"budget.sizeaware.{pct}", fixed.get("sizeaware", {}).get(pct, {}).get("maxsim", {}),
            budget.get(pct, {}).get("maxsim", {}), ("R@1", "R@5", "R@10", "n"),
        )


def _rerank_adaptive_checks(rows, adaptive, reference_root: Path) -> None:
    reference = _load_json(reference_root / "adaptive_maxsim.json").get("table", {})
    for arm, expected in reference.items():
        current = adaptive.get(arm, {})
        _rerank_value_checks(
            rows, f"adaptive.{arm}", current, expected,
            ("reach", "mean_encode_pct", "mean_encoded_tile_count"),
        )
        for scorer in ("plain", "maxsim"):
            _rerank_value_checks(
                rows, f"adaptive.{arm}.{scorer}", current.get(scorer, {}),
                expected.get(scorer, {}), ("R@1", "R@5", "R@10", "n"),
            )


def compare_rerank_references(summary: Mapping[str, Any], reference_root: str | Path) -> dict[str, Any]:
    """Compare reranking outputs with every configured reference surface."""
    root = Path(reference_root)
    metrics = summary.get("metrics", {})
    rows: list[dict[str, Any]] = []
    _rerank_universe_checks(rows, metrics.get("universes", {}), root)
    _rerank_fixed_checks(rows, metrics.get("fixed", {}), root)
    _rerank_curve_checks(rows, metrics.get("fixed", {}), root)
    _rerank_adaptive_checks(rows, metrics.get("adaptive", {}), root)
    mismatches = [row for row in rows if not row["match"]]
    return {"status": "pass" if not mismatches else "fail", "compared": len(rows),
            "matches": len(rows) - len(mismatches), "mismatches": mismatches}


__all__ = [
    "ComparableRecords", "OTM_PROFILE_SOURCES", "ROUTER_PROFILE_SOURCES", "compare_head_records",
    "compare_numbers", "compare_rerank_references", "router_profile_reference",
    "otm_profile_gate",
]

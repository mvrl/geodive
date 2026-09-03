"""Compare displayed table cells and adaptive selections."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> Mapping[str, Any]:
    """Read one gate summary as a mapping."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"summary: expected readable JSON, got {path}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"summary: expected mapping, got {type(value).__name__}")
    return value


def table(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the table from either supported summary envelope."""
    metrics = summary.get("metrics")
    value = metrics.get("table") if isinstance(metrics, Mapping) else summary.get("table")
    if not isinstance(value, Mapping):
        raise ValueError("summary.table: expected mapping, got missing")
    return value


def cells(value: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    """Flatten an arm table into arm-budget cells."""
    output = {}
    for arm, budgets in value.items():
        if not isinstance(budgets, Mapping):
            raise ValueError(f"table.{arm}: expected mapping, got {type(budgets).__name__}")
        if "reach" in budgets:
            output[(str(arm), "adaptive")] = budgets
            continue
        for budget, cell in budgets.items():
            if not isinstance(cell, Mapping):
                raise ValueError(f"table.{arm}.{budget}: expected mapping, got {type(cell).__name__}")
            output[(str(arm), str(budget))] = cell
    return output


def display_equal(left: Any, right: Any, decimals: int) -> bool:
    """Compare values after their display rounding."""
    try:
        return round(float(left), decimals) == round(float(right), decimals)
    except (TypeError, ValueError):
        return left == right


def _boundary_count(records: Mapping[str, Any], key: tuple[str, str]) -> Mapping[str, int]:
    prefix = f"{key[0]}|{key[1]}|"
    selected = [value for name, value in records.get("by_cell", {}).items()
                if name.startswith(prefix)]
    return {"differing": sum(cell["differing"] for cell in selected),
            "total": sum(cell["total"] for cell in selected)}


def cell_gate(
    actual: Mapping[str, Any], reference: Mapping[str, Any], decimals: int,
    records: Mapping[str, Any] | None = None, allow_boundary: bool = False,
) -> dict[str, Any]:
    """Compare reported retrieval cells under the display-boundary policy."""
    actual_cells, reference_cells = cells(table(actual)), cells(table(reference))
    compared, matches, mismatches, boundaries = 0, 0, [], []
    for key in sorted(set(actual_cells).union(reference_cells)):
        cell, expected_cell = actual_cells.get(key), reference_cells.get(key)
        if cell is None or expected_cell is None:
            mismatches.append({"arm": key[0], "budget": key[1], "metric": None,
                               "actual": cell, "reference": expected_cell,
                               "differing": 0, "total": 0})
            continue
        metrics = [name for name in ("reach", "R@1", "R@5", "R@10")
                   if name in cell or name in expected_cell]
        for metric in metrics:
            actual_value, expected = cell.get(metric), expected_cell.get(metric)
            if actual_value is None or expected is None:
                mismatches.append({"arm": key[0], "budget": key[1], "metric": metric,
                                   "actual": actual_value, "reference": expected,
                                   "differing": 0, "total": 0})
                continue
            compared += 1
            if display_equal(actual_value, expected, decimals):
                matches += 1
                continue
            count = _boundary_count(records or {}, key)
            unit = 10.0 ** -decimals
            delta = abs(round(float(actual_value), decimals) - round(float(expected), decimals))
            eligible = (allow_boundary and count["total"] > 0 and
                        count["differing"] / count["total"] <= 0.0001 and
                        math.isclose(delta, unit, abs_tol=unit * 1e-6))
            row = {"arm": key[0], "budget": key[1], "metric": metric,
                   "actual": actual_value, "reference": expected, **count}
            (boundaries if eligible else mismatches).append(row)
    passed = compared > 0 and not mismatches and matches + len(boundaries) == compared
    return {"compared": compared, "matches": matches, "boundary_matches": boundaries,
            "mismatches": mismatches, "status": "pass" if passed else "fail"}


def _selection(summary: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    metrics = summary.get("metrics")
    value = metrics.get("selection") if isinstance(metrics, Mapping) else summary.get("selection", [])
    return value if isinstance(value, Sequence) else []


def selection_gate(actual: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, Any]:
    """Compare selected adaptive thresholds exactly."""
    def indexed(summary):
        return {(int(row["seed"]), int(row["fold"]), str(row["arm"])): row
                for row in _selection(summary)}

    left, right, mismatches, compared, matches = indexed(actual), indexed(reference), [], 0, 0
    if not left and not right:
        return {"compared": 0, "matches": 0, "mismatches": [],
                "status": "not_applicable"}
    for key in sorted(set(left).union(right)):
        row, expected = left.get(key), right.get(key)
        actual_tau = None if row is None else row.get("tau")
        expected_tau = None if expected is None else expected.get("tau", expected.get("margin"))
        if actual_tau is None or expected_tau is None:
            mismatches.append({"key": list(key), "actual": actual_tau,
                               "reference": expected_tau})
            continue
        compared += 1
        if math.isclose(float(actual_tau), float(expected_tau), abs_tol=1e-12):
            matches += 1
        else:
            mismatches.append({"key": list(key), "actual": actual_tau,
                               "reference": expected_tau})
    passed = compared > 0 and not mismatches and matches == compared
    return {"compared": compared, "matches": matches, "mismatches": mismatches,
            "status": "pass" if passed else "fail"}


__all__ = ["cell_gate", "cells", "display_equal", "load_json", "selection_gate", "table"]

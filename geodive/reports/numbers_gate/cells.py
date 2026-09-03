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
    for key, cell in actual_cells.items():
        expected_cell = reference_cells.get(key)
        for metric in (name for name in ("reach", "R@1", "R@5", "R@10") if name in cell):
            compared += 1
            expected = None if expected_cell is None else expected_cell.get(metric)
            if expected is not None and display_equal(cell[metric], expected, decimals):
                matches += 1
                continue
            count = _boundary_count(records or {}, key)
            unit = 10.0 ** -decimals
            delta = math.inf if expected is None else abs(
                round(float(cell[metric]), decimals) - round(float(expected), decimals)
            )
            eligible = (allow_boundary and count["total"] > 0 and
                        count["differing"] / count["total"] <= 0.0001 and
                        math.isclose(delta, unit, abs_tol=unit * 1e-6))
            row = {"arm": key[0], "budget": key[1], "metric": metric,
                   "actual": cell[metric], "reference": expected, **count}
            (boundaries if eligible else mismatches).append(row)
    passed = matches + len(boundaries) == compared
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

    left, right, mismatches = indexed(actual), indexed(reference), []
    for key, row in left.items():
        expected = right.get(key)
        expected_tau = None if expected is None else expected.get("tau", expected.get("margin"))
        if expected_tau is None or not math.isclose(
            float(row["tau"]), float(expected_tau), abs_tol=1e-12,
        ):
            mismatches.append({"key": list(key), "actual": row["tau"],
                               "reference": expected_tau})
    return {"compared": len(left), "matches": len(left) - len(mismatches),
            "mismatches": mismatches, "status": "pass" if not mismatches else "fail"}


__all__ = ["cell_gate", "cells", "display_equal", "load_json", "selection_gate", "table"]

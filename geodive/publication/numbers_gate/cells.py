"""Compare displayed table cells and adaptive selections."""

from __future__ import annotations

import json
from collections.abc import Mapping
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
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"display values: expected numeric values, got {left!r} and {right!r}"
        ) from exc


__all__ = ["cells", "display_equal", "load_json", "table"]

"""Share comparison preset, output, and canonical record helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geodive.costs import budget_label
from geodive.metrics import arm_budget_mask, retrieval_metrics
from geodive.records import CanonicalRecords


@dataclass(frozen=True)
class ComparisonSpec:
    """Describe one fixed comparison preset."""

    name: str
    randomness_source: str
    cost_policy: str
    prepare: Callable[[Any], Any]
    evaluate: Callable[[Any], "ComparisonOutput"]

    @property
    def seed_label(self) -> str:
        """Return the compatibility name for one release."""
        return self.randomness_source


@dataclass(frozen=True)
class ComparisonOutput:
    """Return canonical records, a summary body, and optional artifacts."""

    records: CanonicalRecords
    summary: Mapping[str, Any]
    artifacts: Mapping[str, tuple[str, Any]]


def summary_table(records: CanonicalRecords, k_values: Sequence[int]) -> dict[str, Any]:
    """Aggregate canonical comparison records by arm and requested percentage."""
    arm_col = np.asarray(records.columns["arm"])
    budget = np.asarray(records.columns["budget_pct"])
    rank = np.asarray(records.columns["rank"])
    reached = np.asarray(records.columns["reached"])
    output: dict[str, Any] = {}
    if not len(arm_col):
        raise ValueError("records: expected at least one comparison row, got 0")
    for arm_index, arm in enumerate(records.arms):
        take_arm = arm_col == arm_index
        if not take_arm.any():
            raise ValueError(f"records.arm: expected rows for {arm!r}, got 0")
        output[arm] = {}
        values = sorted(set(float(value) for value in budget[take_arm]))
        for pct in values:
            take = arm_budget_mask(arm_col, budget, arm_index, pct, atol=1e-9, rtol=0.0)
            output[arm][budget_label(pct)] = retrieval_metrics(
                reached[take], rank[take], k_values,
            ).summary()
    return output


def comparison_output(
    records: CanonicalRecords, *, preset: str, dataset: str,
    k_values: Sequence[int], fit: Mapping[str, Any] | None = None,
    details: Mapping[str, Any] | None = None,
    artifacts: Mapping[str, tuple[str, Any]] | None = None,
) -> ComparisonOutput:
    """Build the common in-memory result returned by every comparison preset."""
    summary = {
        "schema_version": 1,
        "method": "compare",
        "preset": str(preset),
        "dataset": str(dataset),
        "metrics": {"table": summary_table(records, k_values)},
        "fit": dict(fit or {}),
        "details": dict(details or {}),
        "status": "ok",
    }
    return ComparisonOutput(records, summary, dict(artifacts or {}))


__all__ = [
    "ComparisonSpec", "ComparisonOutput", "comparison_output", "summary_table",
]

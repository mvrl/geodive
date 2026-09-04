"""Share comparison preset, output, and canonical record helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geodive.costs import budget_label
from geodive.metrics import retrieval_metrics
from geodive.records import CanonicalRecords, make_canonical_records
from geodive.descent.search import plain_rank


@dataclass(frozen=True)
class ArmSpec:
    """Describe one fixed comparison preset."""

    name: str
    seed_label: str
    cost_policy: str
    prepare: Callable[[Any], Any]
    evaluate: Callable[[Any], "ComparisonOutput"]


@dataclass(frozen=True)
class ComparisonOutput:
    """Return canonical records, a summary body, and optional artifacts."""

    records: CanonicalRecords
    summary: Mapping[str, Any]
    artifacts: Mapping[str, tuple[str, Any]]


def empty_rows() -> dict[str, list[Any]]:
    """Return mutable builders for every required canonical column."""
    return {
        "seed": [], "fold": [], "query": [], "site": [], "arm": [],
        "budget_pct": [], "requested_cap": [], "realized_cap": [],
        "reached": [], "rank": [],
    }


def append_visit(
    rows: dict[str, list[Any]], *, seed: int, fold: int, query: int, site: int,
    arm: int, budget_pct: float, requested_cap: int, visited: Sequence[int],
    retrieval: np.ndarray, target: int,
) -> None:
    """Append one traversal outcome to canonical column builders."""
    reached, rank = plain_rank(retrieval, int(target), visited)
    rows["seed"].append(int(seed))
    rows["fold"].append(int(fold))
    rows["query"].append(int(query))
    rows["site"].append(int(site))
    rows["arm"].append(int(arm))
    rows["budget_pct"].append(float(budget_pct))
    rows["requested_cap"].append(int(requested_cap))
    rows["realized_cap"].append(len(visited))
    rows["reached"].append(reached)
    rows["rank"].append(rank)


def canonical_records(
    arms: Sequence[str], rows: Mapping[str, Sequence[Any]], visits: Sequence[Sequence[int]] | None = None,
) -> CanonicalRecords:
    """Freeze comparison row builders into the shared record schema."""
    return make_canonical_records(arms, rows, visits)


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
            take = (arm_col == arm_index) & np.isclose(budget, pct, atol=1e-9, rtol=0.0)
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
    "ArmSpec", "ComparisonOutput", "append_visit", "canonical_records",
    "comparison_output", "empty_rows", "summary_table",
]

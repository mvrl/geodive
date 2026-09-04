"""Test production comparison timing and cascade accounting."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from geodive.comparisons.studies import systems
from geodive.comparisons.cascade import cascade_visits
from geodive.records import make_canonical_records, empty_rows


def test_cached_exhaustive_timing() -> None:
    gallery, queries = np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)[:2]
    values = systems.cached_exhaustive_query_seconds(
        gallery,
        queries,
        warmup=1,
        repeats=2,
    )
    assert len(values) == 2 and all(value >= 0 for value in values)


def test_cascade_orders_expensive_scores_inside_shortlist() -> None:
    cheap = np.asarray([[0.9, 0.8, 0.1]], np.float32)
    expensive = np.asarray([[0.1, 0.9, 1.0]], np.float32)
    np.testing.assert_array_equal(cascade_visits(cheap, expensive, 2), [[1, 0]])


def test_systems_summary_uses_measured_traversal(
    monkeypatch,
    comparison_data,
) -> None:
    rows = empty_rows()
    for key, value in {
        "seed": 0,
        "fold": 0,
        "query": 0,
        "site": 0,
        "arm": 0,
        "budget_pct": 5.0,
        "requested_cap": 2,
        "realized_cap": 2,
        "reached": 1,
        "rank": 1,
    }.items():
        rows[key].append(value)
    records = make_canonical_records(("sizeaware",), rows)
    traversal = {
        "definition": "measured",
        "budgets": {"5.0%": {"budget_nodes": 2, "wall_clock_ms": {"median": 4.0}}},
    }
    latency = {"serial_best_first_sizeaware": traversal}
    config = SimpleNamespace(parameters={"query_limit": 1, "warmup": 0, "repeats": 1})
    monkeypatch.setattr(
        systems,
        "cached_exhaustive_query_seconds",
        lambda *args, **kwargs: [0.25],
    )
    result = systems.evaluate((config, records, comparison_data, latency, {"meta": {}}))
    assert result.records is records
    assert result.summary["details"]["traversal"] == traversal
    assert "decision_seconds" not in result.records.columns

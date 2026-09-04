"""Compare reranking summaries with the published reference surfaces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from geodive.publication.numbers_gate.cells import display_equal, load_json


def _required_table(path: Path) -> Mapping[str, Any]:
    value = load_json(path).get("table")
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{path.name}.table: expected non-empty mapping, got {value!r}")
    return value


def _rerank_value_checks(
    rows: list[dict[str, Any]], name: str, actual: Mapping[str, Any],
    expected: Mapping[str, Any], metrics: Sequence[str], decimals: int = 2,
) -> None:
    for metric in metrics:
        left, right = actual.get(metric), expected.get(metric)
        match = left is not None and right is not None and display_equal(left, right, decimals)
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
    reference = load_json(reference_root / "exhaustive_maxsim.json")
    mapping = {
        "cosine": "exhaustive_cosine_warm_index",
        "full_gallery": "exhaustive_maxsim",
        "cosine_shortlist": "warm_cosine_top200_then_maxsim",
    }
    for current, source_key in mapping.items():
        _rerank_value_checks(
            rows, f"universes.{current}", metrics.get(current, {}),
            reference.get(source_key, {}), ("R@1", "R@5", "R@10"),
        )


def _rerank_fixed_checks(rows, fixed, reference_root: Path) -> None:
    canonical = load_json(reference_root / "rerank_canonical.json")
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
        reference = _required_table(reference_root / filename)
        for arm, values in reference.items():
            for pct, expected in values.items():
                current = fixed.get(arm, {}).get(pct, {})
                _rerank_value_checks(
                    rows, f"fixed.{arm}.{pct}.{scorer}", current.get(scorer, {}),
                    expected, ("reach", "R@1", "R@5", "R@10", "n"),
                )


def _rerank_curve_checks(rows, fixed, reference_root: Path) -> None:
    all_arms = _required_table(reference_root / "rerank_all_arms/summary.json")
    for arm, values in all_arms.items():
        for pct, expected in values.items():
            current = fixed.get(arm, {}).get(pct, {})
            for scorer in ("plain", "maxsim"):
                _rerank_value_checks(
                    rows, f"curve.{arm}.{pct}.{scorer}", current.get(scorer, {}),
                    expected.get(scorer, {}), ("reach", "R@1", "R@5", "R@10", "n"),
                )
    lowhigh = _required_table(reference_root / "rerank_lowhigh_maxsim_cells.json")
    for pct, expected in lowhigh.items():
        current = fixed.get("sizeaware", {}).get(pct, {})
        _rerank_value_checks(
            rows, f"lowhigh.sizeaware.{pct}", current.get("maxsim", {}),
            expected.get("maxsim", {}), ("R@1", "R@5", "R@10", "n"),
        )
    budget = load_json(reference_root / "budget_sweep.json").get("table", {}).get("sizeaware", {})
    for pct in ("5.0", "6.0", "7.0", "8.0", "9.0", "10.0"):
        _rerank_value_checks(
            rows, f"budget.sizeaware.{pct}", fixed.get("sizeaware", {}).get(pct, {}).get("maxsim", {}),
            budget.get(pct, {}).get("maxsim", {}), ("R@1", "R@5", "R@10", "n"),
        )


def _rerank_adaptive_checks(rows, adaptive, reference_root: Path) -> None:
    reference = _required_table(reference_root / "adaptive_maxsim.json")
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


__all__ = ["compare_rerank_references"]

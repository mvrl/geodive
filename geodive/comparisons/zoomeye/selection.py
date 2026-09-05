"""Select a deterministic site-first cohort with balanced marginal distributions."""

from __future__ import annotations

import bisect
import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

STRAT_FIELDS = ("target_depth", "area_quartile", "category_bucket")


def assign_area_quartiles(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Assign area quartiles separately within each target depth."""
    by_depth: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_depth[int(row["target_depth"])].append(index)
    cutpoints = {}
    for depth in sorted(by_depth):
        indices = by_depth[depth]
        values = np.asarray([rows[index]["size_frac"] for index in indices], dtype=np.float64)
        cuts = [float(value) for value in np.quantile(values, [0.25, 0.5, 0.75], method="linear")]
        cutpoints[str(depth)] = cuts
        for index, value in zip(indices, values):
            rows[index]["area_quartile"] = bisect.bisect_right(cuts, float(value)) + 1
    return cutpoints


def fold_rare_categories(rows: list[dict[str, Any]], minimum: int = 5) -> dict[str, int]:
    """Fold categories below the parent-pool count threshold into other_rare."""
    counts = Counter(str(row["category"]) for row in rows)
    for row in rows:
        category = str(row["category"])
        row["category_bucket"] = category if counts[category] >= minimum else "other_rare"
    return dict(sorted(counts.items()))


def _deviation_after(counts, targets, candidate, next_size: int) -> float:
    deviation = 0.0
    for field in STRAT_FIELDS:
        for value, target_prop in targets[field].items():
            observed = counts[field][value] + int(value == candidate[field])
            deviation += abs(observed / float(next_size) - target_prop)
    return deviation


def select_stratified(
    rows: Sequence[Mapping[str, Any]], *, size: int, seed: int
) -> tuple[list[int], list[dict[str, Any]]]:
    """Cover sites first, allow two per site, then relax only the site cap."""
    if size <= 0 or size > len(rows):
        raise ValueError(f"parameters.subset_size: expected integer in [1, {len(rows)}], got {size}")
    targets = {
        field: {key: count / float(len(rows)) for key, count in Counter(row[field] for row in rows).items()}
        for field in STRAT_FIELDS
    }
    selected: list[int] = []
    selected_set: set[int] = set()
    site_counts: Counter = Counter()
    counts = {field: Counter() for field in STRAT_FIELDS}
    exceptions = []
    tie_hash = [hashlib.sha256(f"{seed}|{row['inst_id']}".encode("utf-8")).hexdigest() for row in rows]

    def choose(eligible: Iterable[int]) -> int:
        return min(
            eligible,
            key=lambda index: (_deviation_after(counts, targets, rows[index], len(selected) + 1), tie_hash[index]),
        )

    def add(index: int) -> None:
        selected.append(index)
        selected_set.add(index)
        site_counts[str(rows[index]["site_id"])] += 1
        for field in STRAT_FIELDS:
            counts[field][rows[index][field]] += 1

    sites = sorted({str(row["site_id"]) for row in rows})
    while len(site_counts) < len(sites) and len(selected) < size:
        eligible = [
            index
            for index, row in enumerate(rows)
            if index not in selected_set and site_counts[str(row["site_id"])] == 0
        ]
        if not eligible:
            break
        add(choose(eligible))
    while len(selected) < size:
        eligible = [
            index
            for index, row in enumerate(rows)
            if index not in selected_set and site_counts[str(row["site_id"])] < 2
        ]
        if not eligible:
            exceptions.append(
                {"kind": "per_site_cap_relaxed", "selected_before_relaxation": len(selected), "requested": size}
            )
            break
        add(choose(eligible))
    while len(selected) < size:
        add(choose(index for index in range(len(rows)) if index not in selected_set))
    return selected, exceptions


def _distribution(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, dict[str, float | int]]:
    counts = Counter(str(row[field]) for row in rows)
    return {
        value: {"count": int(count), "proportion": count / float(len(rows))} for value, count in sorted(counts.items())
    }


def distribution_audit(parent: Sequence[Mapping[str, Any]], subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Report site, depth, area, category, and zoom distributions for both pools."""
    return {
        field: {"parent_pool": _distribution(parent, field), "subset": _distribution(subset, field)}
        for field in ("site_id", *STRAT_FIELDS, "target_zoom")
    }

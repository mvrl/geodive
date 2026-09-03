"""Compare canonical descent records and fitted head states."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geodive.bounds.bundle import HeadRecord, read_head_bundle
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


def _decode(values: np.ndarray) -> np.ndarray:
    return np.asarray([
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values
    ])


def current_records(path: str | Path) -> ComparableRecords:
    """Read records written by the lean record contract."""
    records = read_canonical_records(path)
    columns = records.columns
    arm = np.asarray(records.arms)[np.asarray(columns["arm"], dtype=np.int64)]
    count = len(records)
    tau = np.asarray(columns.get("tau", np.full(count, np.nan)), dtype=np.float64)
    ranker = _decode(np.asarray(columns.get("ranker", np.full(count, ""))))
    return ComparableRecords(
        arm, np.asarray(columns["seed"], np.int64), np.asarray(columns["query"], np.int64),
        np.asarray(columns["budget_pct"], np.float64),
        np.asarray(columns["reached"], np.int8), np.asarray(columns["rank"], np.int64),
        np.asarray(columns["realized_cap"], np.int64), tau, ranker,
    )


def reference_records(path: str | Path) -> ComparableRecords:
    """Read records written by the reference producer contract."""
    with np.load(Path(path), allow_pickle=False) as archive:
        arm = _decode(np.asarray(archive["arms"]))[
            np.asarray(archive["arm"], dtype=np.int64)
        ]
        count = len(arm)
        budget = np.asarray(archive["pct"], np.float64) if "pct" in archive.files else np.full(count, np.nan)
        cap = np.asarray(archive["enc"], np.int64) if "enc" in archive.files else np.full(count, -1, np.int64)
        tau = np.asarray(archive["margin"], np.float64) if "margin" in archive.files else np.full(count, np.nan)
        rank_name = "rank" if "rank" in archive.files else "plain_rank"
        ranker = _decode(np.asarray(archive["ranker"])) if "ranker" in archive.files else np.full(count, "")
        return ComparableRecords(
            arm, np.asarray(archive["seed"], np.int64),
            np.asarray(archive["query"], np.int64), budget,
            np.asarray(archive["reached"], np.int8),
            np.asarray(archive[rank_name], np.int64), cap, tau, ranker,
        )


def _budget_key(value: float) -> float | None:
    return None if not np.isfinite(value) else round(float(value), 8)


def _key(records: ComparableRecords, index: int) -> tuple[int, int, str, float | None, str]:
    return (
        int(records.seed[index]), int(records.query[index]), str(records.arm[index]),
        _budget_key(float(records.budget[index])), str(records.ranker[index]),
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
    actual: ComparableRecords, left: int, reference: ComparableRecords, right: int,
) -> tuple[bool, dict[str, Any]]:
    reach = int(actual.reached[left]) == int(reference.reached[right])
    rank = int(actual.rank[left]) == int(reference.rank[right])
    cap = int(reference.realized_cap[right]) < 0 or (
        int(actual.realized_cap[left]) == int(reference.realized_cap[right])
    )
    row = {
        "actual": {"reached": int(actual.reached[left]), "rank": int(actual.rank[left]),
                   "cap": int(actual.realized_cap[left])},
        "reference": {"reached": int(reference.reached[right]),
                      "rank": int(reference.rank[right]),
                      "cap": int(reference.realized_cap[right])},
    }
    return reach and rank and cap, {"reach": reach, "rank": rank, "cap": cap, **row}


def record_gate(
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
            missing.append([*key, source]); counts["differing"] += 1
            continue
        reference, other = references[source], indices[source][key]
        matched, row = _mismatch(actual, position, reference, other)
        reach_matches += int(row["reach"]); rank_matches += int(row["rank"])
        cap_matches += int(row["cap"]); exact += int(row["reach"] and row["rank"])
        if not matched:
            mismatch_count += 1; counts["differing"] += 1
            if len(mismatches) < 100:
                mismatches.append({"key": list(key), "source": source,
                                   "actual": row["actual"], "reference": row["reference"]})
    by_cell = {"|".join(map(str, key)): value for key, value in groups.items()}
    eligible = bool(mismatch_count) and not missing and all(
        cell["differing"] / cell["total"] <= 0.0001 for cell in groups.values()
    )
    passed = len(actual.arm) > 0 and exact == len(actual.arm) and not missing and not mismatch_count
    return {
        "expected": len(actual.arm), "compared": len(actual.arm) - len(missing),
        "exact": exact, "reach_matches": reach_matches, "rank_matches": rank_matches,
        "cap_matches": cap_matches, "missing": missing, "mismatch_count": mismatch_count,
        "mismatch_examples": mismatches, "by_cell": by_cell,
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
    actual: Sequence[HeadRecord], reference_bundle: str | Path, arms: Sequence[str],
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
        overall_exact &= exact; overall_max = max(overall_max, maximum)
    passed = compared > 0 and overall_exact
    return {"compared": compared, "bit_exact": passed, "status": "pass" if passed else "fail",
            "max_abs_weight_diff": overall_max, "cells": cells}


__all__ = [
    "ComparableRecords", "compare_head_records", "current_records", "record_gate",
    "reference_records",
]

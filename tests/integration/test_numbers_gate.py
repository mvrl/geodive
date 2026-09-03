"""Test the numbers gate on synthetic, boundary, and reference artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from geodive.bounds.bundle import read_head_bundle
from geodive.bounds.fit import FitOptions
from geodive.descent import RunnerOptions, load_descent_data, run_descent
from geodive.io import atomic_write
from geodive.records import make_canonical_records, write_canonical_records
from geodive.reports.numbers_gate import (
    OTM_PROFILE_SOURCES,
    ROUTER_PROFILE_SOURCES,
    compare_numbers,
    otm_profile_gate,
    router_profile_reference,
)


def _synthetic_files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    columns = {
        "seed": [0, 0], "fold": [0, 0], "query": [3, 4], "site": [1, 1],
        "arm": [0, 0], "budget_pct": [5.0, 5.0], "requested_cap": [10, 10],
        "realized_cap": [10, 10], "reached": [1, 0], "rank": [2, 11],
        "tau": [np.nan, np.nan],
    }
    records = make_canonical_records(("cosine",), columns)
    lean_records, reference_records = tmp_path / "lean.npz", tmp_path / "reference.npz"
    write_canonical_records(lean_records, records)
    np.savez_compressed(
        reference_records, arms=np.asarray(["cosine"]), seed=np.asarray([0, 0]),
        query=np.asarray([3, 4]), site=np.asarray([1, 1]), arm=np.asarray([0, 0]),
        pct=np.asarray([5.0, 5.0]), reached=np.asarray([1, 0]), rank=np.asarray([2, 11]),
        enc=np.asarray([10, 10]),
    )
    table = {"cosine": {"5.0": {"reach": 50.0, "R@1": 0.0,
                                    "R@5": 50.0, "R@10": 50.0}}}
    lean_summary, reference_summary = tmp_path / "lean.json", tmp_path / "reference.json"
    atomic_write(lean_summary, {"metrics": {"table": table, "selection": []}}, kind="json")
    atomic_write(reference_summary, {"table": table, "selection": []}, kind="json")
    return lean_summary, lean_records, reference_summary, reference_records


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _current(path: Path, rank: np.ndarray, ranker: np.ndarray | None = None) -> None:
    count = len(rank)
    query = np.zeros(count) if ranker is not None else np.arange(count)
    columns = {"seed": np.zeros(count), "fold": np.zeros(count),
               "query": query, "site": query,
               "arm": np.zeros(count), "budget_pct": np.full(count, 5.0),
               "requested_cap": np.full(count, 10), "realized_cap": np.full(count, 10),
               "reached": np.ones(count), "rank": rank}
    if ranker is not None:
        columns["ranker"] = ranker
    write_canonical_records(path, make_canonical_records(("sizeaware",), columns))


def _reference(path: Path, rank: np.ndarray, ranker: np.ndarray | None = None) -> None:
    count = len(rank)
    query = np.zeros(count) if ranker is not None else np.arange(count)
    values = {"arms": np.asarray(["sizeaware"]), "seed": np.zeros(count),
              "query": query, "site": query, "arm": np.zeros(count),
              "pct": np.full(count, 5.0), "enc": np.full(count, 10),
              "reached": np.ones(count), "rank": rank}
    if ranker is not None:
        values["ranker"] = ranker
    np.savez(path, **values)


def test_synthetic_gate_reports_exact_records_and_cell_drift(tmp_path: Path) -> None:
    paths = _synthetic_files(tmp_path)
    report = compare_numbers(*paths)
    assert report["status"] == "pass"
    assert report["records"]["exact"] == 2
    with np.load(paths[3], allow_pickle=False) as archive:
        payload = {key: np.asarray(archive[key]) for key in archive.files}
    payload["enc"] = np.asarray([9, 10])
    np.savez_compressed(paths[3], **payload)
    report = compare_numbers(*paths)
    assert report["records"]["status"] == "fail"
    assert report["records"]["mismatch_count"] == 1
    payload["enc"] = np.asarray([10, 10])
    np.savez_compressed(paths[3], **payload)
    summary = json.loads(paths[0].read_text())
    summary["metrics"]["table"]["cosine"]["5.0"]["R@5"] = 49.0
    atomic_write(paths[0], summary, kind="json", mode="replace")
    report = compare_numbers(*paths)
    assert report["status"] == "fail"
    assert report["cells"]["mismatches"][0]["metric"] == "R@5"


@pytest.mark.integration
@pytest.mark.reference
def test_real_loaded_heads_match_reference_endpoints_on_subset(
    tmp_path: Path,
    bound_cache_stem: Path,
    router_head_bundle: Path,
    router_summary: Path,
    router_records: Path,
) -> None:
    data = load_descent_data(bound_cache_stem)
    bundle = read_head_bundle(router_head_bundle)
    options = RunnerOptions(
        mode="fixed", arms=("cosine", "direct_pinball", "sizeaware", "oracle"),
        seeds=(0,), k=3, budget_pcts=(5.0, 10.0, 15.0, 25.0), n_boot=10,
        baseline_arm="sizeaware", device="cpu", query_limit=5, fit=FitOptions(epochs=0),
    )
    result = run_descent(data, options, head_bundle=bundle)
    records = tmp_path / "real.records.npz"
    summary = tmp_path / "real.json"
    write_canonical_records(records, result.records)
    atomic_write(summary, {"metrics": {"table": result.table, "selection": []}}, kind="json")
    gate = compare_numbers(summary, records, router_summary, router_records)
    assert gate["records"]["status"] == "pass"
    assert gate["records"]["exact"] == len(result.records)


@pytest.mark.reference
def test_router_profiles_use_fixed_tdm_reference(
    router_summary: Path, tdm_verification: Path,
) -> None:
    router = json.loads(router_summary.read_text())
    verification = json.loads(tdm_verification.read_text())
    submitted = router_profile_reference("submitted", router, router, verification)
    fixed = submitted["table"]["tdm"]["10.0"]
    assert round(fixed["R@1"], 1) == 40.5
    assert round(fixed["R@5"], 1) == 56.5
    assert round(fixed["R@10"], 1) == 60.7
    assert submitted["table"]["cosine"] == router["table"]["cosine"]
    assert ROUTER_PROFILE_SOURCES["submitted"][-1] == (
        "tdm", "25.0", "image.tdm_paper"
    )
    assert ROUTER_PROFILE_SOURCES["camera_ready"] == (("*", "*", "lean_summary"),)
    current = router_profile_reference("camera_ready", router, router, verification)
    assert current["table"] == router["table"]
    assert any(row["arm"] == "tdm" and row["budget"] == "10.0"
               for row in current["differences_from_submitted"])


def test_otm_profile_gate_bounds_only_the_audited_cpu_population() -> None:
    observations = {
        arm: {"differing": differing, "total": total, "max_cell_delta": delta}
        for arm, _, _, differing, total, delta in OTM_PROFILE_SOURCES["submitted"]
    }
    result = otm_profile_gate("submitted", observations)
    assert result["status"] == "pass"
    observations["otm_r3"]["differing"] += 1
    result = otm_profile_gate("submitted", observations)
    assert result["status"] == "fail"
    assert result["source_map"][-1]["status"] == "fail"
    observations["otm_r3"]["differing"] -= 1
    observations["otm_r3"]["total"] += 1
    assert otm_profile_gate("submitted", observations)["status"] == "fail"


def test_otm_camera_ready_profile_requires_exact_records() -> None:
    exact = {"otm_r0": {"differing": 0, "total": 120_000, "max_cell_delta": 0.0}}
    assert otm_profile_gate("camera_ready", exact)["status"] == "pass"
    exact["otm_r0"]["differing"] = 1
    assert otm_profile_gate("camera_ready", exact)["status"] == "fail"


def test_ranker_is_part_of_record_identity(tmp_path: Path) -> None:
    rank = np.asarray([1, 2])
    ranker = np.asarray(["plain", "maxsim"])
    _current(tmp_path / "lean.npz", rank, ranker)
    _reference(tmp_path / "old.npz", rank, ranker)
    summary = {"table": {"sizeaware": {"5.0": {"reach": 100.0, "R@10": 100.0}}}}
    _write_json(tmp_path / "lean.json", summary); _write_json(tmp_path / "old.json", summary)
    result = compare_numbers(tmp_path / "lean.json", tmp_path / "lean.npz",
                             tmp_path / "old.json", tmp_path / "old.npz")
    assert result["status"] == "pass"


def test_submitted_one_unit_boundary_reports_differing_count(tmp_path: Path) -> None:
    count = 10_000
    lean_rank, old_rank = np.full(count, 10), np.full(count, 10)
    old_rank[-1] = 11
    _current(tmp_path / "lean.npz", lean_rank); _reference(tmp_path / "old.npz", old_rank)
    lean = {"table": {"sizeaware": {"5.0": {"reach": 100.0, "R@10": 100.0}}}}
    old = {"table": {"sizeaware": {"5.0": {"reach": 100.0, "R@10": 99.99}},
                     "tdm": {key: {} for key in ("5.0", "10.0", "25.0")}}}
    fixed = {key: {"reach": {"percent_float64": 0.0}} for key in ("5.0", "10.0", "25.0")}
    _write_json(tmp_path / "lean.json", lean); _write_json(tmp_path / "old.json", old)
    _write_json(tmp_path / "tdm.json", {"full_precision_cells": {"fixed": fixed}})
    result = compare_numbers(tmp_path / "lean.json", tmp_path / "lean.npz",
                             tmp_path / "old.json", tmp_path / "old.npz", profile="submitted",
                             tdm_reference=tmp_path / "tdm.json")
    assert result["status"] == "pass"
    assert result["cells"]["boundary_matches"][0]["differing"] == 1


def test_submitted_boundary_rejects_excess_record_drift(tmp_path: Path) -> None:
    count = 10_000
    lean_rank, old_rank = np.full(count, 10), np.full(count, 10)
    old_rank[-2:] = 11
    _current(tmp_path / "lean.npz", lean_rank); _reference(tmp_path / "old.npz", old_rank)
    lean = {"table": {"sizeaware": {"5.0": {"reach": 100.0, "R@10": 100.0}}}}
    old = {"table": {"sizeaware": {"5.0": {"reach": 100.0, "R@10": 99.99}},
                     "tdm": {key: {} for key in ("5.0", "10.0", "25.0")}}}
    fixed = {key: {"reach": {"percent_float64": 0.0}} for key in ("5.0", "10.0", "25.0")}
    _write_json(tmp_path / "lean.json", lean); _write_json(tmp_path / "old.json", old)
    _write_json(tmp_path / "tdm.json", {"full_precision_cells": {"fixed": fixed}})
    result = compare_numbers(tmp_path / "lean.json", tmp_path / "lean.npz",
                             tmp_path / "old.json", tmp_path / "old.npz", profile="submitted",
                             tdm_reference=tmp_path / "tdm.json")
    assert result["status"] == "fail"
    assert result["records"]["by_cell"]["sizeaware|5.0|"] == {
        "total": count, "differing": 2,
    }

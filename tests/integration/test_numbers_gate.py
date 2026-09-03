"""Test the numbers gate on synthetic and optional real artifacts."""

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
    ROUTER_PROFILE_SOURCES,
    compare_numbers,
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
    table = {"cosine": {"5.0": {"reach": 50.0, "R@1": 0.0, "R@5": 50.0, "R@10": 50.0}}}
    lean_summary, reference_summary = tmp_path / "lean.json", tmp_path / "reference.json"
    atomic_write(lean_summary, {"metrics": {"table": table, "selection": []}}, kind="json")
    atomic_write(reference_summary, {"table": table, "selection": []}, kind="json")
    return lean_summary, lean_records, reference_summary, reference_records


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
    assert report["cells"]["mismatches"] == [
        {"arm": "cosine", "budget": "5.0", "metric": "R@5", "lean": 49.0, "reference": 50.0}
    ]


@pytest.mark.integration
@pytest.mark.reference
def test_real_loaded_heads_match_reference_endpoints_on_subset(
    tmp_path: Path, reference_root: Path,
) -> None:
    cache = reference_root / "results/bound_cache/cropmid_final_dense20k"
    root = reference_root / "results_pull/unified_2026-08-28"
    data = load_descent_data(cache)
    bundle = read_head_bundle(root / "router_all_arms.heads.pt")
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
    gate = compare_numbers(
        summary, records, root / "router_all_arms.json",
        root / "router_all_arms.records.npz",
    )
    assert gate["records"]["status"] == "pass"
    assert gate["records"]["exact"] == len(result.records)


@pytest.mark.reference
def test_router_profiles_use_fixed_tdm_reference(reference_root: Path) -> None:
    artifact_root = reference_root / "results_pull"
    router = json.loads(
        (artifact_root / "unified_2026-08-28/router_all_arms.json").read_text()
    )
    verification = json.loads(
        (artifact_root / "tdm_fix_verify/verification.json").read_text()
    )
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
    assert any(
        row["arm"] == "tdm" and row["budget"] == "10.0"
        for row in current["differences_from_submitted"]
    )

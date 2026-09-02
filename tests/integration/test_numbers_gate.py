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
from geodive.reports.numbers_gate import compare_numbers

REAL_CACHE = Path("/Users/hamzaiqbal/grad/boundeo_dan/results/bound_cache/cropmid_final_dense20k")
REAL_ROOT = Path("/Users/hamzaiqbal/grad/boundeo_dan/results_pull/unified_2026-08-28")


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
@pytest.mark.skipif(
    not REAL_CACHE.with_suffix(".npz").is_file() or not (REAL_ROOT / "router_all_arms.records.npz").is_file(),
    reason="real descent artifacts are unavailable",
)
def test_real_loaded_heads_match_reference_endpoints_on_subset(tmp_path: Path) -> None:
    data = load_descent_data(REAL_CACHE)
    bundle = read_head_bundle(REAL_ROOT / "router_all_arms.heads.pt")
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
        summary, records, REAL_ROOT / "router_all_arms.json",
        REAL_ROOT / "router_all_arms.records.npz",
    )
    assert gate["records"]["status"] == "pass"
    assert gate["records"]["exact"] == len(result.records)

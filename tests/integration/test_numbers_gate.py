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
    MECHANISM_PROFILE_SOURCES,
    ROUTER_PROFILE_SOURCES,
    compare_numbers,
    mechanism_profile_reference,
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
    assert ROUTER_PROFILE_SOURCES["camera_ready"] == (("*", "*", "lean_summary"),)
    current = router_profile_reference("camera_ready", router, router, verification)
    assert current["table"] == router["table"]
    assert any(
        row["arm"] == "tdm" and row["budget"] == "10.0"
        for row in current["differences_from_submitted"]
    )


def test_mechanism_profiles_route_submitted_rows_to_artifacts() -> None:
    beam_path = "results_pull/tdm_adopt_v2/r2/beam/ambient111.json"
    references = {beam_path: {"table": {"tdm": {
        str(width): {"beam": {"R@10": width}, "bestfirst": {"R@10": width + 1}}
        for width in (16, 64, 128, 512)
    }}}}
    rows = (
        ("results_pull/mechanisms/greedy_path.json", "greedy_path"),
        ("results_pull/mechanisms/attention_sampling.json", "attention_sampling"),
        ("results_pull/mechanisms_v3/levelsync_fixed_w512.json", "levelsync_topk"),
        ("results_pull/mechanisms/zoomsearch_transplant.json", "zoomsearch_transplant"),
    )
    for index, (path, arm) in enumerate(rows):
        references[path] = {"table": {arm: {"10.0": {"R@10": index}},
                                               "sizeaware": {"10.0": {"R@10": index + 10}}}}
    submitted = mechanism_profile_reference("submitted", {}, references)
    assert submitted["rows"]["beam_64"]["method"]["R@10"] == 64
    assert submitted["rows"]["levelsync"]["reference"]["10.0"]["R@10"] == 12
    assert {row["basis"] for row in submitted["source_map"]} == {
        "legacy_cache", "missing_bound_sidecar", "missing_head_sidecar",
    }
    current_rows = {"greedy": {"method": {"10.0": {"R@10": 4}}}}
    current = mechanism_profile_reference("camera_ready", current_rows, {})
    assert current["rows"] == current_rows
    assert MECHANISM_PROFILE_SOURCES["camera_ready"][0][-1] == "current_cache"

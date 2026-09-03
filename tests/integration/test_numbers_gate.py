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
from geodive.metrics import retrieval_metrics
from geodive.records import make_canonical_records, write_canonical_records
from geodive.reports.numbers_gate import (
    BEAM_WIDTHS,
    COMPARISON_SOURCE_MAP,
    MECHANISM_PROFILE_SOURCES,
    OTM_PROFILE_SOURCES,
    ROUTER_PROFILE_SOURCES,
    mechanism_profile_reference,
    otm_profile_gate,
    router_profile_reference,
)
from tests.gates import compare_numbers


def _synthetic_files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    columns = {
        "seed": [0, 0], "fold": [0, 0], "query": [3, 4], "site": [1, 1],
        "arm": [0, 0], "budget_pct": [5.0, 5.0], "requested_cap": [10, 10],
        "realized_cap": [10, 10], "reached": [1, 0], "rank": [2, 11],
        "tau": [np.nan, np.nan],
    }
    records = make_canonical_records(("cosine",), columns)
    actual_records, reference_records = tmp_path / "actual.npz", tmp_path / "reference.npz"
    write_canonical_records(actual_records, records)
    np.savez_compressed(
        reference_records, arms=np.asarray(["cosine"]), seed=np.asarray([0, 0]),
        query=np.asarray([3, 4]), site=np.asarray([1, 1]), arm=np.asarray([0, 0]),
        pct=np.asarray([5.0, 5.0]), reached=np.asarray([1, 0]), rank=np.asarray([2, 11]),
        enc=np.asarray([10, 10]),
    )
    table = {"cosine": {"5.0": {"reach": 50.0, "R@1": 0.0,
                                    "R@5": 50.0, "R@10": 50.0}}}
    actual_summary, reference_summary = tmp_path / "actual.json", tmp_path / "reference.json"
    atomic_write(actual_summary, {"metrics": {"table": table, "selection": []}}, kind="json")
    atomic_write(reference_summary, {"table": table, "selection": []}, kind="json")
    return actual_summary, actual_records, reference_summary, reference_records


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _current(
    path: Path, rank: np.ndarray, ranker: np.ndarray | None = None, arm: str = "sizeaware",
) -> None:
    count = len(rank)
    query = np.zeros(count) if ranker is not None else np.arange(count)
    columns = {"seed": np.zeros(count), "fold": np.zeros(count),
               "query": query, "site": query,
               "arm": np.zeros(count), "budget_pct": np.full(count, 5.0),
               "requested_cap": np.full(count, 10), "realized_cap": np.full(count, 10),
               "reached": np.ones(count), "rank": rank}
    if ranker is not None:
        columns["ranker"] = ranker
    write_canonical_records(path, make_canonical_records((arm,), columns))


def _reference(
    path: Path, rank: np.ndarray, ranker: np.ndarray | None = None, arm: str = "sizeaware",
) -> None:
    count = len(rank)
    query = np.zeros(count) if ranker is not None else np.arange(count)
    values = {"arms": np.asarray([arm]), "seed": np.zeros(count),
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
    tdm_source = ROUTER_PROFILE_SOURCES["submitted"][-1]
    assert (tdm_source.arm, tdm_source.budget, tdm_source.basis) == (
        "tdm", "25.0", "image.tdm_paper"
    )
    assert tdm_source.record_reference == (
        "results_pull/tdm_fix_verify/run_ambient111.records.npz"
    )
    assert ROUTER_PROFILE_SOURCES["camera_ready"][0].cell_reference == "actual_summary"
    current = router_profile_reference("camera_ready", router, router, verification)
    assert current["table"] == router["table"]
    assert any(row["arm"] == "tdm" and row["budget"] == "10.0"
               for row in current["differences_from_submitted"])


@pytest.mark.reference
def test_router_reference_cells_are_unchanged_by_shared_miss_masking(
    router_summary: Path, router_records: Path,
) -> None:
    reference = json.loads(router_summary.read_text())["table"]
    with np.load(router_records, allow_pickle=False) as archive:
        arms = tuple(str(value) for value in archive["arms"])
        arm_ids = np.asarray(archive["arm"])
        budgets = np.asarray(archive["pct"])
        reached = np.asarray(archive["reached"]).astype(bool)
        ranks = np.asarray(archive["rank"])
    assert np.all(ranks[~reached] > 10)
    for arm_id, arm in enumerate(arms):
        for budget, cell in reference[arm].items():
            take = (arm_ids == arm_id) & np.isclose(budgets, float(budget))
            actual = retrieval_metrics(reached[take], ranks[take], (1, 5, 10)).summary()
            for metric in ("reach", "R@1", "R@5", "R@10"):
                assert actual[metric] == round(float(cell[metric]), 2)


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
    _current(tmp_path / "actual.npz", rank, ranker)
    _reference(tmp_path / "reference.npz", rank, ranker)
    summary = {"table": {"sizeaware": {"5.0": {"reach": 100.0, "R@10": 100.0}}}}
    _write_json(tmp_path / "actual.json", summary); _write_json(tmp_path / "reference.json", summary)
    result = compare_numbers(tmp_path / "actual.json", tmp_path / "actual.npz",
                             tmp_path / "reference.json", tmp_path / "reference.npz")
    assert result["status"] == "pass"


def test_submitted_tdm_gate_uses_the_paper_record_reference(tmp_path: Path) -> None:
    ranks = np.asarray([1, 2])
    _current(tmp_path / "actual.npz", ranks, arm="tdm")
    _reference(tmp_path / "router.npz", np.asarray([8, 9]), arm="tdm")
    _reference(tmp_path / "tdm.npz", ranks, arm="tdm")
    cell = {"reach": 100.0, "R@1": 50.0, "R@5": 100.0, "R@10": 100.0}
    table = {"tdm": {str(budget): cell for budget in (5.0, 10.0, 25.0)}}
    _write_json(tmp_path / "actual.json", {"table": table})
    _write_json(tmp_path / "router.json", {"table": table})
    fixed = {str(budget): {
        name: {"percent_float64": value} for name, value in cell.items()
    } for budget in (5.0, 10.0, 25.0)}
    _write_json(tmp_path / "tdm.json", {"full_precision_cells": {"fixed": fixed}})
    result = compare_numbers(
        tmp_path / "actual.json", tmp_path / "actual.npz",
        tmp_path / "router.json", tmp_path / "router.npz", profile="submitted",
        tdm_reference=tmp_path / "tdm.json", tdm_records=tmp_path / "tdm.npz",
    )
    assert result["status"] == "pass"
    assert result["records"]["exact"] == 2


def test_submitted_one_unit_boundary_reports_differing_count(tmp_path: Path) -> None:
    count = 10_000
    actual_rank, reference_rank = np.full(count, 10), np.full(count, 10)
    reference_rank[-1] = 11
    _current(tmp_path / "actual.npz", actual_rank); _reference(tmp_path / "reference.npz", reference_rank)
    actual = {"table": {
        "sizeaware": {"5.0": {"reach": 100.0, "R@10": 100.0}},
        "tdm": {key: {"reach": 0.0} for key in ("5.0", "10.0", "25.0")},
    }}
    reference = {"table": {"sizeaware": {"5.0": {"reach": 100.0, "R@10": 99.99}},
                     "tdm": {key: {} for key in ("5.0", "10.0", "25.0")}}}
    fixed = {key: {"reach": {"percent_float64": 0.0}} for key in ("5.0", "10.0", "25.0")}
    _write_json(tmp_path / "actual.json", actual); _write_json(tmp_path / "reference.json", reference)
    _write_json(tmp_path / "tdm.json", {"full_precision_cells": {"fixed": fixed}})
    result = compare_numbers(tmp_path / "actual.json", tmp_path / "actual.npz",
                             tmp_path / "reference.json", tmp_path / "reference.npz", profile="submitted",
                             tdm_reference=tmp_path / "tdm.json")
    assert result["status"] == "pass"
    assert result["cells"]["boundary_matches"][0]["differing"] == 1


def test_submitted_boundary_rejects_excess_record_drift(tmp_path: Path) -> None:
    count = 10_000
    actual_rank, reference_rank = np.full(count, 10), np.full(count, 10)
    reference_rank[-2:] = 11
    _current(tmp_path / "actual.npz", actual_rank); _reference(tmp_path / "reference.npz", reference_rank)
    actual = {"table": {
        "sizeaware": {"5.0": {"reach": 100.0, "R@10": 100.0}},
        "tdm": {key: {"reach": 0.0} for key in ("5.0", "10.0", "25.0")},
    }}
    reference = {"table": {"sizeaware": {"5.0": {"reach": 100.0, "R@10": 99.99}},
                     "tdm": {key: {} for key in ("5.0", "10.0", "25.0")}}}
    fixed = {key: {"reach": {"percent_float64": 0.0}} for key in ("5.0", "10.0", "25.0")}
    _write_json(tmp_path / "actual.json", actual); _write_json(tmp_path / "reference.json", reference)
    _write_json(tmp_path / "tdm.json", {"full_precision_cells": {"fixed": fixed}})
    result = compare_numbers(tmp_path / "actual.json", tmp_path / "actual.npz",
                             tmp_path / "reference.json", tmp_path / "reference.npz", profile="submitted",
                             tdm_reference=tmp_path / "tdm.json")
    assert result["status"] == "fail"
    assert result["records"]["by_cell"]["sizeaware|5.0|"] == {
        "total": count, "differing": 2,
    }


def test_comparison_baselines_use_canonical_descent_sources() -> None:
    assert set(COMPARISON_SOURCE_MAP) == {
        "otm.image_fullgrid", "otm.image_sizeaware_control", "vas.paper_fullgrid",
        "rl_pointer.image_ninecell", "mechanisms.paper", "otm.text_s74",
        "rl_pointer.text_s74",
    }
    for arm, source in COMPARISON_SOURCE_MAP.values():
        assert arm == "sizeaware"
        assert source.startswith("descent/")


def test_mechanism_profiles_route_submitted_rows_to_artifacts() -> None:
    beam_path = "results_pull/tdm_adopt_v2/r2/beam/ambient111.json"
    references = {"mechanism_beam": {"table": {"tdm": {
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
        source_key = "mechanisms_levelsync" if "v3" in path else "mechanisms_submitted"
        references[f"{source_key}/{Path(path).name}"] = {
            "table": {arm: {"10.0": {"R@10": index}},
                      "sizeaware": {"10.0": {"R@10": index + 10}}},
            "cost_accounting": {"avg_encode_pct": {arm: 10.0}},
        }
    submitted = mechanism_profile_reference("submitted", references)
    assert submitted["rows"]["beam_64"]["beam"]["R@10"] == 64
    assert submitted["rows"]["levelsync"]["reference"]["10.0"]["R@10"] == 12
    assert {row["basis"] for row in submitted["source_map"]} == {
        "legacy_cache", "missing_bound_sidecar", "missing_head_sidecar",
    }
    exact_rows = ("greedy", "attention", "levelsync_5", "levelsync_10",
                  "levelsync_25", "zoomsearch")
    references["mechanism_exact_cap"] = {"rows": {
        name: {"method": {"R@10": index}, "reference": {"R@10": index + 1},
               "enc_pct": 5.0078 if name == "levelsync_5" else 10.0}
        for index, name in enumerate(exact_rows)
    }}
    current = mechanism_profile_reference("camera_ready", references)
    assert current["rows"]["greedy"]["method"]["5.0"]["R@10"] == 0
    assert current["rows"]["levelsync"]["method"] == {
        "5.0": {"R@10": 2}, "10.0": {"R@10": 3}, "25.0": {"R@10": 4},
    }
    assert current["rows"]["levelsync"]["enc_pct"]["5.0"] == 5.0078
    non_beam = [source for source in MECHANISM_PROFILE_SOURCES["camera_ready"]
                if not source.row.startswith("beam_")]
    assert {source.basis for source in non_beam} == {"current_cache"}
    assert {source.source_key for source in non_beam} == {"mechanism_exact_cap"}
    assert not any(source.method_path == "rows.levelsync.method" for source in non_beam)


def test_camera_ready_beam_rows_stay_on_the_submitted_beam_artifact() -> None:
    beam = [source for source in MECHANISM_PROFILE_SOURCES["camera_ready"]
            if source.row.startswith("beam_")]
    assert [source.row for source in beam] == [f"beam_{width}" for width in BEAM_WIDTHS]
    assert {source.source_key for source in beam} == {"mechanism_beam"}
    assert {source.basis for source in beam} == {"submitted_beam"}
    submitted = [source for source in MECHANISM_PROFILE_SOURCES["submitted"]
                 if source.row.startswith("beam_")]
    assert {source.basis for source in submitted} == {"missing_head_sidecar"}

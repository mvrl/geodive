"""Test publication verification gates fail closed on empty comparisons."""

from __future__ import annotations

import dataclasses
import json
import types
from pathlib import Path

import numpy as np
import pytest

import geodive.reports.verification as verification
import geodive.reports.verify as verify_runner
from geodive.report_config import load_report_config, load_verify_config
from geodive.reports.numbers_gate.cells import cell_gate, selection_gate
from geodive.reports.provenance import _camera_ready_flags
import geodive.reports.numbers_gate.records as record_checks
from geodive.reports.numbers_gate.records import ComparableRecords, record_gate

ROOT = Path(__file__).parents[2]


def _report(tmp_path: Path):
    report = load_report_config(ROOT / "paper/configs/tables.yaml")
    return dataclasses.replace(report, output=str(tmp_path))


def _empty_records() -> ComparableRecords:
    return ComparableRecords(
        *(np.asarray([], dtype=dtype) for dtype in (
            str, np.int64, np.int64, np.float64, np.int8, np.int64,
            np.int64, np.float64, str,
        ))
    )


def test_cell_gate_rejects_empty_actual_and_reports_zero_compared() -> None:
    reference = {"table": {"cosine": {"5.0": {"reach": 50.0, "R@10": 40.0}}}}
    result = cell_gate({"table": {}}, reference, 1)
    assert result["status"] == "fail"
    assert result["compared"] == 0
    assert result["mismatches"][0]["arm"] == "cosine"


def test_selection_gate_rejects_missing_reference_counterpart() -> None:
    reference = {"selection": [{"seed": 0, "fold": 1, "arm": "sizeaware", "tau": 0.2}]}
    result = selection_gate({"selection": []}, reference)
    assert result["status"] == "fail"
    assert result["compared"] == 0
    assert result["mismatches"][0]["reference"] == 0.2


def test_record_gate_rejects_zero_actual_rows() -> None:
    records = _empty_records()
    result = record_gate(records, {"reference": records}, lambda _arm, _budget: "reference")
    assert result["status"] == "fail"
    assert result["expected"] == result["compared"] == 0


def test_head_gate_rejects_zero_filtered_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(record_checks, "read_head_bundle", lambda _path: types.SimpleNamespace(heads=[]))
    result = record_checks.compare_head_records([], tmp_path / "unused.pt", ("sizeaware",))
    assert result["status"] == "fail"
    assert result["compared"] == 0
    assert not result["bit_exact"]


def test_cells_reject_missing_reference_ledgers(tmp_path: Path) -> None:
    report = _report(tmp_path)
    counts = {"m_t3": 45, "s_t1": 56, "s_t6": 20, "s_t7": 18,
              "s_t8": 93, "s_t9": 40, "s_t10": 35}
    (tmp_path / "ledgers").mkdir()
    (tmp_path / "reference_ledgers").mkdir()
    for name, count in counts.items():
        (tmp_path / "ledgers" / f"{name}.json").write_text(
            json.dumps({"count": count, "literals": {"cell": "1.0"}}), encoding="utf-8",
        )
    result = verification._cells(report)
    assert result["status"] == "fail"
    assert result["compared"] == 0
    assert result["missing_references"] == sorted(counts)


def test_identities_ignore_an_inactive_profile_input_that_exists(tmp_path: Path) -> None:
    report = _report(tmp_path)
    inactive = tmp_path / "camera-ready-only.json"
    inactive.write_text("{}\n", encoding="utf-8")
    assets = {f"asset-{index}": {"artifacts": []} for index in range(33)}
    (tmp_path / report.manifest).write_text(json.dumps({
        "profile": "submitted",
        "assets": assets,
        "external_inputs": [{
            "path": str(inactive), "available": False, "bytes": None, "sha256": None,
        }],
    }))
    result = verification._identities(report)
    assert result["status"] == "pass"
    assert result["artifacts"] == 0


def test_identities_reject_a_snapshot_from_another_profile(tmp_path: Path) -> None:
    report = _report(tmp_path)
    assets = {f"asset-{index}": {"artifacts": []} for index in range(33)}
    (tmp_path / report.manifest).write_text(json.dumps({
        "profile": "camera_ready", "assets": assets, "external_inputs": [],
    }))
    result = verification._identities(report)
    assert result["status"] == "fail"
    assert "profile expected submitted, got camera_ready" in result["failures"]


def test_verify_runner_passes_the_cli_write_mode_through(monkeypatch) -> None:
    config = load_verify_config(ROOT / "paper/configs/verify.yaml")
    report = load_report_config(ROOT / "paper/configs/tables.yaml")
    calls = []
    monkeypatch.setattr(verify_runner, "load_report_config", lambda _path: report)
    monkeypatch.setattr(
        verification, "run_verification",
        lambda actual_config, actual_report, mode: calls.append(
            (actual_config, actual_report, mode)
        ),
    )
    verify_runner.execute(config, "error")
    assert calls == [(config, report, "error")]


def test_tables_reject_empty_actual_directory(tmp_path: Path) -> None:
    report = dataclasses.replace(
        _report(tmp_path), emitters=("tab_ablation_joint",), reference_tables="references",
    )
    (tmp_path / "tables").mkdir()
    (tmp_path / "references").mkdir()
    (tmp_path / "references/tab_ablation_joint.tex").write_text("reference\n", encoding="utf-8")
    result = verification._tables(report)
    assert result["status"] == "fail"
    assert result["compared"] == 0
    assert result["missing_actual"] == ["tab_ablation_joint.tex"]


def test_camera_ready_tables_allow_the_profile_controlled_ablation(tmp_path: Path) -> None:
    report = dataclasses.replace(
        _report(tmp_path), profile="camera_ready", emitters=("tab_ablation_joint",),
        reference_tables="references",
    )
    (tmp_path / "tables").mkdir()
    (tmp_path / "references").mkdir()
    (tmp_path / "tables/tab_ablation_joint.tex").write_text("camera ready\n", encoding="utf-8")
    (tmp_path / "references/tab_ablation_joint.tex").write_text("submitted\n", encoding="utf-8")
    result = verification._tables(report)
    assert result["status"] == "pass"
    assert result["expected_changes"] == ["tab_ablation_joint.tex"]


def test_camera_flag_snapshot_excludes_machine_availability() -> None:
    flags = _camera_ready_flags()
    assert len(flags) == 7
    assert all("available" not in row for row in flags)
    assert {row["source_kind"] for row in flags} == {"builtin", "directory", "file"}


def test_camera_flag_gate_resolves_availability_at_gate_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = dataclasses.replace(_report(tmp_path), profile="camera_ready")
    (tmp_path / report.provenance).write_text(json.dumps({
        "camera_ready_flags": _camera_ready_flags(),
    }))
    paths = {
        "rl_pointer": tmp_path / "rl_pointer",
        "encoders": tmp_path / "encoders",
        "router_records": tmp_path / "router.records.npz",
        "mechanism_exact_cap": tmp_path / "s_t9_exact_cap.json",
        "exhaustive_maxsim": tmp_path / "exhaustive_maxsim.json",
        "text_results": tmp_path / "text_results",
    }
    for name in ("rl_pointer", "encoders", "text_results"):
        paths[name].mkdir()
    for name in ("router_records", "exhaustive_maxsim"):
        paths[name].touch()
    monkeypatch.setattr(verification, "source_paths", lambda _report: paths)
    monkeypatch.chdir(ROOT)

    missing = verification._camera_flags(report)
    assert missing["status"] == "fail"
    assert missing["unavailable"] == ["s_t9.reference_cap"]

    paths["mechanism_exact_cap"].touch()
    ready = verification._camera_flags(report)
    assert ready["status"] == "pass"
    assert all(row["available"] for row in ready["flags"])


def test_a_required_check_may_not_end_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A required check that reports skip must fail the overall verification."""
    report = _report(tmp_path)
    config = load_verify_config(ROOT / "paper/configs/verify.yaml")
    config = dataclasses.replace(config, output=str(tmp_path / "gate.json"))
    for name in ("_identities", "_cells", "_tables", "_figures", "_camera_flags",
                 "_repository"):
        monkeypatch.setattr(verification, name, lambda *args, _name=name: {
            "name": _name, "status": "pass",
        })
    monkeypatch.setattr(verification, "_gate_identities", lambda *_args: {})
    monkeypatch.setattr(verification, "_cells", lambda *_args: {
        "name": "cells", "status": "skip", "reason": "deliberately skipped",
    })
    with pytest.raises(ValueError, match="failures.*cells"):
        verification.run_verification(config, report, "replace")
    payload = json.loads((tmp_path / "gate.json").read_text())
    assert payload["status"] == "fail"

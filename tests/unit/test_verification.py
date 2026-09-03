"""Test publication verification gates fail closed on empty comparisons."""

from __future__ import annotations

import dataclasses
import json
import types
from pathlib import Path

import numpy as np
import pytest

import geodive.reports.verification as verification
from geodive.report_config import load_report_config, load_verify_config
from geodive.reports.numbers_gate.cells import cell_gate, selection_gate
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


def test_a_required_check_may_not_end_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A required check that reports skip must fail the overall verification."""
    report = _report(tmp_path)
    config = load_verify_config(ROOT / "paper/configs/verify.yaml")
    config = dataclasses.replace(config, output=str(tmp_path / "gate.json"))
    for name in ("_identities", "_cache", "_determinism", "_records", "_closure",
                 "_endpoints", "_rerank", "_cells", "_tables", "_figures", "_camera_flags",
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


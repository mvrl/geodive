"""Verify that only declared unresolved provenance rows pass the gate."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from geodive.publication import verification
from geodive.publication.config import load_report_config
from geodive.publication.provenance import unresolved_rows

ROOT = Path(__file__).parents[2]

EXPECTED = [
    {
        "asset": "S-P2",
        "field": "learned_stop.encode_range",
        "reason": "source artifact is not in the local compact bundle",
    },
    {
        "asset": "S-P4",
        "field": "continental_tile_counts",
        "reason": "source calculation is not in the published artifact bundle",
    },
]


def test_unresolved_rows_match_the_frozen_payload() -> None:
    rows = unresolved_rows()
    assert rows == EXPECTED
    assert [list(row) for row in rows] == [["asset", "field", "reason"]] * 2
    submitted = json.loads((ROOT / "paper/submitted/PROVENANCE.json").read_text())
    assert submitted["unresolved"] == rows


def test_camera_flag_gate_rejects_unwaived_unresolved_rows(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "results"))
    monkeypatch.chdir(ROOT)
    report = load_report_config(ROOT / "paper/configs/tables.yaml")
    report = dataclasses.replace(report, output=str(tmp_path))
    submitted = json.loads((ROOT / "paper/submitted/PROVENANCE.json").read_text())
    provenance_path = tmp_path / report.provenance
    payload = {
        "camera_ready_flags": submitted["camera_ready_flags"],
        "unresolved": [{"asset": "S-P9", "field": "unknown", "reason": "missing"}],
    }
    provenance_path.write_text(json.dumps(payload), encoding="utf-8")

    rejected = verification._camera_flags(report)

    assert rejected["status"] == "fail"
    assert rejected["unresolved"] == 1
    assert rejected["unwaived"] == payload["unresolved"]

    payload["unresolved"] = EXPECTED
    provenance_path.write_text(json.dumps(payload), encoding="utf-8")
    accepted = verification._camera_flags(report)
    assert accepted["status"] == "pass"
    assert accepted["unresolved"] == 2
    assert accepted["unwaived"] == []

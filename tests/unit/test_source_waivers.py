"""Verify that only declared unresolved source rows pass verification."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from geodive.publication import verification
from geodive.publication.config import load_report_config
from geodive.publication.sources import unresolved_rows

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
    snapshot = json.loads((ROOT / "paper/submitted/sources.json").read_text())
    assert snapshot["unresolved"] == rows


def test_camera_flags_reject_unwaived_unresolved_rows(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "results"))
    monkeypatch.chdir(ROOT)
    report = load_report_config(ROOT / "paper/configs/tables.yaml")
    report = dataclasses.replace(report, output=str(tmp_path))
    snapshot = json.loads((ROOT / "paper/submitted/sources.json").read_text())
    sources_path = tmp_path / report.sources
    payload = {
        "camera_ready_flags": snapshot["camera_ready_flags"],
        "unresolved": [{"asset": "S-P9", "field": "unknown", "reason": "missing"}],
    }
    sources_path.write_text(json.dumps(payload), encoding="utf-8")

    rejected = verification._camera_flags(report)

    assert rejected["status"] == "fail"
    assert rejected["unresolved"] == 1
    assert rejected["unwaived"] == payload["unresolved"]

    payload["unresolved"] = EXPECTED
    sources_path.write_text(json.dumps(payload), encoding="utf-8")
    accepted = verification._camera_flags(report)
    assert accepted["status"] == "pass"
    assert accepted["unresolved"] == 2
    assert accepted["unwaived"] == []

"""Test all standalone TeX emitters against the frozen submitted layouts."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from geodive.reports.tables import TABLE_INPUTS, non_comment_text, render_table

ROOT = Path(__file__).parents[2]
ARTIFACTS = ROOT / "paper_artifacts"


@pytest.mark.parametrize("name", tuple(TABLE_INPUTS))
def test_submitted_emitter_matches_non_comment_lines(name: str) -> None:
    source = json.loads((ARTIFACTS / "inputs" / f"{TABLE_INPUTS[name]}.json").read_text())
    actual = render_table(name, source, "submitted", ARTIFACTS / "reference_tables")
    expected = (ARTIFACTS / "reference_tables" / f"{name}.tex").read_text()
    assert non_comment_text(actual) == non_comment_text(expected)


def test_cascade_cost_cell_supports_both_profiles() -> None:
    path = ARTIFACTS / "inputs/s_t5_main_full.json"
    source = json.loads(path.read_text())
    submitted = render_table("supp_tab_main_full", source, "submitted", ARTIFACTS / "reference_tables")
    corrected = copy.deepcopy(source)
    corrected["costs"]["cascade_tflops"] = 367.0
    camera = render_table("supp_tab_main_full", corrected, "camera_ready", ARTIFACTS / "reference_tables")
    assert "Cascade ($K{=}100$) & 21.3\\% & 9.6 & 551 &" in submitted
    assert "Cascade ($K{=}100$) & 21.3\\% & 9.6 & 367 &" in camera


def test_camera_ready_labels_top_two_hundred_maxsim() -> None:
    source = json.loads((ARTIFACTS / "inputs/m_t2_rerank.json").read_text())
    text = render_table("tab_rerank", source, "camera_ready", ARTIFACTS / "reference_tables")
    assert "$+$ MaxSim (cosine top 200)" in text

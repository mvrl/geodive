"""Test standalone TeX emitters against their publication profile layouts."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import geodive.publication.tables as tables
from geodive.publication.assets import TABLE_EMITTER_INPUTS
from geodive.publication.tables import non_comment_text, render_table

ROOT = Path(__file__).parents[2]
ARTIFACTS = ROOT / "paper/submitted"
N_NODES = 20_608


def _source(name: str) -> dict:
    source = json.loads((ARTIFACTS / "inputs" / f"{TABLE_EMITTER_INPUTS[name]}.json").read_text())
    if name == "supp_tab_main_full":
        _set_cascade_shortlist(source, 100)
    return source


def _set_cascade_shortlist(source: dict, shortlist: int) -> None:
    costs = source["costs"]
    base_latency = costs["cascade_latency_forwards"] - 100
    latency_forwards = base_latency + shortlist
    costs.update(
        {
            "cascade_shortlist": shortlist,
            "cascade_encode_pct": 100.0 * latency_forwards / N_NODES,
            "cascade_seconds": costs["forward_ms_per_tile"] * latency_forwards / 1000.0,
            "cascade_tflops": costs["gflops_per_tile"] * latency_forwards / 1000.0,
        }
    )


@pytest.mark.parametrize("name", tuple(TABLE_EMITTER_INPUTS))
def test_submitted_emitter_matches_non_comment_lines(name: str) -> None:
    source = _source(name)
    actual = render_table(name, source, "submitted")
    expected = (ARTIFACTS / "reference_tables" / f"{name}.tex").read_text()
    assert non_comment_text(actual) == non_comment_text(expected)


def test_cascade_cost_cell_supports_both_profiles() -> None:
    source = _source("supp_tab_main_full")
    reference_text = render_table("supp_tab_main_full", source, "submitted")
    alternate_source = copy.deepcopy(source)
    alternate_source["costs"]["cascade_tflops"] = 367.0
    camera = render_table("supp_tab_main_full", alternate_source, "camera_ready")
    row = next(line for line in reference_text.splitlines() if line.startswith("Cascade"))
    assert row == "Cascade ($K{=}100$) & 21.3\\% & 9.6 & 551 & 53.2 & 72.5 & 77.0 & .617 \\\\"
    assert "Cascade ($K{=}100$) & 21.3\\% & 9.6 & 367 &" in camera


def test_cascade_shortlist_changes_label_costs_and_quality_row() -> None:
    source = _source("supp_tab_main_full")
    _set_cascade_shortlist(source, 250)
    rendered = render_table("supp_tab_main_full", source, "submitted")
    row = next(line for line in rendered.splitlines() if line.startswith("Cascade"))
    assert row == "Cascade ($K{=}250$) & 22.0\\% & 9.9 & 570 & 58.4 & 80.6 & 86.5 & .683 \\\\"


def test_camera_ready_labels_top_two_hundred_maxsim() -> None:
    source = json.loads((ARTIFACTS / "inputs/m_t2_rerank.json").read_text())
    text = render_table("tab_rerank", source, "camera_ready")
    assert "$+$ MaxSim (cosine top 200)" in text


MUTATIONS = (
    ("tab_ablation_joint", ("rows", 0, "submitted_display", 0), 61.34, "Cosine &", 1),
    ("tab_rerank", ("fixed", "table", "plain", "10.0", "R@1"), 58.12, "\\name{} &", 2),
    ("supp_tab_text_encoders", ("rows", "clip", "exhaustive_r50"), 10.22, "CLIP ViT-L/14 &", 1),
    ("supp_tab_encoders", ("rows", "frozen_dinov3", "cosine"), 28.73, "DINOv3-SAT, frozen &", 1),
    (
        "supp_tab_strata",
        ("submitted", "by_size", "5.0", "300-600", "paired", "sizeaware", "reach", "delta"),
        8.21,
        "5\\% & [300, 600)",
        3,
    ),
    ("supp_tab_main_full", ("record_metrics", "cosine", "10.0", "R@1"), 43.12, "Raw cosine descent &", 4),
)


def _replace(source: dict, path: tuple[str | int, ...], value: float) -> dict:
    changed = copy.deepcopy(source)
    target = changed
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return changed


@pytest.mark.parametrize("name,path,value,prefix,cell_index", MUTATIONS)
def test_source_mutation_changes_only_intended_cell(
    name: str,
    path: tuple[str | int, ...],
    value: float,
    prefix: str,
    cell_index: int,
) -> None:
    source = _source(name)
    before = render_table(name, source, "submitted").splitlines()
    after = render_table(name, _replace(source, path, value), "submitted").splitlines()
    changed_lines = [index for index, pair in enumerate(zip(before, after)) if pair[0] != pair[1]]
    assert len(before) == len(after)
    assert changed_lines == [next(index for index, line in enumerate(before) if line.startswith(prefix))]
    index = changed_lines[0]
    before_cells, after_cells = before[index].split(" & "), after[index].split(" & ")
    assert len(before_cells) == len(after_cells)
    assert [i for i, pair in enumerate(zip(before_cells, after_cells)) if pair[0] != pair[1]] == [cell_index]


def test_missing_row_computation_leaves_rejected_placeholders(monkeypatch: pytest.MonkeyPatch) -> None:
    source = json.loads((ARTIFACTS / "inputs/m_t1_ablation.json").read_text())
    render_ablation = tables._ablation

    def without_cosine(data: dict, profile: str) -> dict[str, str]:
        replacements = render_ablation(data, profile)
        return {key: value for key, value in replacements.items() if ":cosine" not in key}

    monkeypatch.setattr(tables, "_ablation", without_cosine)
    with pytest.raises(ValueError, match="table placeholders: expected none, got"):
        render_table("tab_ablation_joint", source, "submitted")

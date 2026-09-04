"""Verify preferred figure vocabulary and compatibility surfaces."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

from geodive.publication import assets, figure_config, figures
from geodive.publication.figure_config import FigureInputs, load_figure_config
from geodive.publication.renderers import budgeted_traversal, money_traversal

ROOT = Path(__file__).parents[2]


def test_figure_asset_constants_have_distinct_preferred_names() -> None:
    assert assets.FIGURE_ASSETS is assets.FIGURE_DISPLAY_FILES
    assert figure_config.FIGURE_ASSETS is figure_config.FIGURE_MACHINE_IDS
    assert isinstance(assets.FIGURE_DISPLAY_FILES, dict)
    assert isinstance(figure_config.FIGURE_MACHINE_IDS, set)
    assert set(assets.FIGURE_DISPLAY_FILES) == {
        "M-F1", "M-F2", "M-F3", "M-F4", "M-F5",
        "S-F1", "S-F2", "S-F3", "S-F4",
    }


def test_figure_config_uses_role_based_input_names() -> None:
    config = load_figure_config(ROOT / "paper/configs/figures.yaml")
    assert config.inputs.unified_results_root == "unified"
    assert config.inputs.crop_results_root == "crop_v3"
    assert config.inputs.policy_results_root == "policy_fullgrid"
    assert config.inputs.text_results_root == "text_probe_dan"
    assert config.inputs.traversal_cases_root == "qual_cases"
    assert config.inputs.traversal_custody_manifest.endswith(
        "inputs/s_f4_money_traversal.json"
    )
    names = {field.name for field in dataclasses.fields(FigureInputs)}
    assert names.isdisjoint({"unified", "crop", "policy", "text"})
    assert assets.FIGURE_ASSETS["S-F4"] == "money_traversal.pdf"
    config_names = {field.name for field in dataclasses.fields(figure_config.FigureConfig)}
    assert config_names.isdisjoint({"static_root", "static_manifest"})


def test_historical_traversal_renderer_reexports_preferred_implementation() -> None:
    for name in ("render", "load_values", "load_specs", "_find_image", "_warn_duplicate_tiles"):
        assert getattr(money_traversal, name) is getattr(budgeted_traversal, name)


def test_copy_through_reference_is_relative_to_results_root(
    tmp_path: Path, monkeypatch,
) -> None:
    data_root = tmp_path / "data"
    results_root = tmp_path / "outside" / "results"
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(data_root))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(results_root))
    config = load_figure_config(ROOT / "paper/configs/figures.yaml")
    reference_root = Path(config.inputs.reference_root)
    reference_root.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "paper/submitted/reference_figures/m_f1.pdf",
        reference_root / "m_f1.pdf",
    )
    monkeypatch.setattr(figures, "compare_pdfs", lambda *_args, **_kwargs: 1.0)

    row = figures._render_one(config, "m_f1", results_root / "rendered", "error")

    assert row["plotted_values"]["static_source"] == (
        "paper/artifacts/reference_figures/m_f1.pdf"
    )

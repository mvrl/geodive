"""Verify figure identifiers, serialized filenames, and input paths."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

from geodive.io import roots
from geodive.publication import assets, figure_config, figures
from geodive.publication.figure_config import FigureInputs, load_figure_config

ROOT = Path(__file__).parents[2]


def test_figure_identifiers_map_to_display_files_and_machine_ids() -> None:
    assert isinstance(assets.FIGURE_DISPLAY_FILES, dict)
    assert isinstance(figure_config.FIGURE_MACHINE_IDS, set)
    assert set(assets.FIGURE_DISPLAY_FILES) == {
        "M-F1",
        "M-F2",
        "M-F3",
        "M-F4",
        "M-F5",
        "S-F1",
        "S-F2",
        "S-F3",
        "S-F4",
    }
    assert figure_config.FIGURE_MACHINE_IDS == {name.lower().replace("-", "_") for name in assets.FIGURE_DISPLAY_FILES}


def test_figure_config_preserves_input_paths_and_custody_identity() -> None:
    config = load_figure_config(ROOT / "paper/configs/figures.yaml")
    bundle = roots().data / "results_pull"
    assert config.inputs.unified_results_root == str(bundle / "unified")
    assert config.inputs.crop_results_root == str(bundle / "crop_v3")
    assert config.inputs.policy_results_root == str(bundle / "policy_fullgrid")
    assert config.inputs.text_results_root == str(bundle / "text_probe")
    assert config.inputs.traversal_cases_root == str(bundle / "qual_cases")
    assert config.inputs.traversal_custody_manifest.endswith("inputs/s_f4_money_traversal.json")
    names = {field.name for field in dataclasses.fields(FigureInputs)}
    assert names == {
        "unified_results_root",
        "crop_results_root",
        "policy_results_root",
        "text_results_root",
        "qualitative",
        "traversal_custody_manifest",
        "traversal_cases_root",
        "traversal_winners_root",
        "traversal_tile_roots",
        "corpus_git",
        "corpus_dense",
        "reference_root",
    }
    assert assets.FIGURE_DISPLAY_FILES["S-F4"] == "money_traversal.pdf"
    assert assets.FIGURE_CUSTODY_INPUTS["S-F4"] == "s_f4_money_traversal"


def test_copy_through_reference_is_relative_to_results_root(
    tmp_path: Path,
    monkeypatch,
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

    assert row["plotted_values"]["static_source"] == ("paper/artifacts/reference_figures/m_f1.pdf")

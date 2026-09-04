"""Verify preferred figure vocabulary and compatibility surfaces."""

from __future__ import annotations

import shutil
from pathlib import Path

from geodive.publication import figures
from geodive.publication.figure_config import load_figure_config

ROOT = Path(__file__).parents[2]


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

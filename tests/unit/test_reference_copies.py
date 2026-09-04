"""Verify the submitted generated and frozen reference roles remain distinct and equal."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from paper.verify import main as verify_main

ROOT = Path(__file__).parents[2]
SUBMITTED = ROOT / "paper/submitted"


def test_submitted_generated_and_reference_copies_are_identical() -> None:
    for generated_name, reference_name in (
        ("tables", "reference_tables"),
        ("ledgers", "reference_ledgers"),
    ):
        generated_root = SUBMITTED / generated_name
        reference_root = SUBMITTED / reference_name
        for generated in generated_root.iterdir():
            if not generated.is_file():
                continue
            reference = reference_root / generated.name
            assert reference.is_file(), generated.name
            assert generated.read_bytes() == reference.read_bytes(), generated.name


def test_verification_compares_generated_against_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_root = tmp_path / "data"
    results_root = tmp_path / "results"
    data_root.mkdir()
    (results_root / "paper").mkdir(parents=True)
    artifacts = results_root / "paper/artifacts"
    shutil.copytree(SUBMITTED, artifacts)
    generated = artifacts / "tables/tab_rerank.tex"
    original = generated.read_text(encoding="utf-8")
    changed = original.replace("59.8", "59.9", 1)
    assert changed != original
    generated.write_text(changed, encoding="utf-8")
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(data_root))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(results_root))
    with pytest.raises(ValueError, match="tables"):
        verify_main(
            [
                "--config",
                str(ROOT / "paper/configs/verify.yaml"),
                "--output",
                str(results_root / "report.json"),
            ]
        )

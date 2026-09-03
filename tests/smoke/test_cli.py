"""Smoke-test parsing and data-free dry runs for every stage."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from geodive.cli import main

ROOT = Path(__file__).parents[2]
TEXT_PRESETS = {
    "data_text.yaml": (
        "text.captions", "text.caption_merge", "text.context", "text.caption_example",
    ),
    "cache_text.yaml": (
        "text.adapted", "text.subset_s74", "text.clip", "text.openclip",
        "text.remoteclip", "text.georsclip", "text.siglip2",
    ),
    "descent_text.yaml": (
        "text.gallery_s74_ext", "text.ablation_s74", "text.adaptive_s74", "text.tower_s74",
    ),
    "rerank_text.yaml": ("text.gallery_s74_ext",),
    "compare_text.yaml": ("otm.text_s74", "rl_pointer.text_s74"),
}


@pytest.mark.parametrize("config_path", sorted((ROOT / "configs").glob("*.yaml")))
def test_every_shipped_config_dry_runs_without_data(config_path: Path, capsys) -> None:
    stage = yaml.safe_load(config_path.read_text())["stage"]
    data_root = Path.cwd() / ".missing-smoke-data"
    assert not data_root.exists()
    assert main([stage, "--config", str(config_path), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert f'"stage": "{stage}"' in output
    assert not data_root.exists()


def test_resume_and_overwrite_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "data",
                "--config",
                str(ROOT / "configs/data.yaml"),
                "--dry-run",
                "--resume",
                "--overwrite",
            ]
        )


@pytest.mark.parametrize(
    ("filename", "preset"),
    [(filename, preset) for filename, presets in TEXT_PRESETS.items() for preset in presets],
)
def test_every_text_preset_dry_runs(filename: str, preset: str, capsys) -> None:
    config = ROOT / "configs" / filename
    stage = yaml.safe_load(config.read_text())["stage"]
    assert main([stage, "--config", str(config), "--preset", preset, "--dry-run"]) == 0
    assert f'"preset": "{preset}"' in capsys.readouterr().out


def test_unknown_cli_flag_is_rejected() -> None:
    with pytest.raises(SystemExit):
        main(["descent", "--config", "configs/descent.yaml", "--unknown"])

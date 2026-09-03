"""Smoke-test parsing and data-free dry runs for every stage."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from geodive.cli import STAGES, build_parser, main

ROOT = Path(__file__).parents[2]


@pytest.mark.parametrize("stage", STAGES)
def test_every_stage_accepts_only_common_surface(stage: str) -> None:
    args = build_parser().parse_args(
        [
            stage,
            "--config",
            f"configs/{stage.replace('-', '_')}.yaml",
            "--output",
            "result",
            "--seed",
            "7",
            "--device",
            "cpu",
            "--workers",
            "2",
            "--preset",
            "selected",
            "--dry-run",
            "--resume",
        ]
    )
    assert args.stage == stage
    assert args.seed == 7
    assert args.preset == "selected"
    assert args.resume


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

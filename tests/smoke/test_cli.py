"""Smoke-test every plain script with all shipped configurations."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytest.importorskip("matplotlib")

from eval.cache import main as cache_main
from eval.compare import main as compare_main
from eval.descent import main as descent_main
from eval.fit import main as fit_main
from eval.rerank import main as rerank_main
from paper.figures import main as figures_main
from paper.qualitative import main as qualitative_main
from paper.tables import main as tables_main
from paper.verify import main as verify_main
from train.export import main as export_main
from train.train import main as train_main

ROOT = Path(__file__).parents[2]
SHIPPED_CONFIGS = sorted([
    *(ROOT / "train").glob("*.yaml"),
    *(ROOT / "eval/configs").glob("*.yaml"),
    *(ROOT / "paper/configs").glob("*.yaml"),
])
MAINS = {
    "cache": cache_main,
    "compare": compare_main,
    "data": cache_main,
    "descent": descent_main,
    "export-checkpoint": export_main,
    "figures": figures_main,
    "fit": fit_main,
    "qualitative": qualitative_main,
    "report": tables_main,
    "rerank": rerank_main,
    "train": train_main,
    "verify": verify_main,
}


def _script(config_path: Path):
    name = config_path.name
    if config_path.parent.name == "train":
        return export_main if name == "export.yaml" else train_main
    if config_path.parent.parent.name == "paper":
        return {
            "figures.yaml": figures_main,
            "qualitative.yaml": qualitative_main,
            "verify.yaml": verify_main,
            "verify_camera_ready.yaml": verify_main,
        }.get(name, tables_main)
    if name.startswith(("descent_", "text_descent_")):
        return descent_main
    if name.startswith(("rerank_", "text_rerank_")):
        return rerank_main
    if name.startswith(("compare_", "text_compare_")):
        return compare_main
    if name.startswith("fit_"):
        return fit_main
    return cache_main


@pytest.mark.parametrize("config_path", SHIPPED_CONFIGS)
def test_every_shipped_config_dry_runs_without_data(config_path: Path, capsys) -> None:
    assert _script(config_path)(["--config", str(config_path), "--dry-run"]) == 0
    assert '"script":' in capsys.readouterr().out


def test_each_config_contains_one_experiment() -> None:
    for path in SHIPPED_CONFIGS:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "presets" not in raw
        assert "defaults" not in raw


def test_the_plan_says_what_happens_to_an_existing_output(capsys) -> None:
    """Both branches are reported, and neither reads as a failed plan."""
    arguments = ["--config", str(ROOT / "eval/configs/data_validate.yaml"), "--dry-run"]

    assert cache_main([*arguments, "--overwrite"]) == 0
    assert '"existing_output": "replace"' in capsys.readouterr().out

    assert cache_main(arguments) == 0
    assert '"existing_output": "fail"' in capsys.readouterr().out


def test_unknown_script_flag_is_rejected() -> None:
    with pytest.raises(SystemExit):
        descent_main(["--config", "eval/configs/descent_router.yaml", "--unknown"])

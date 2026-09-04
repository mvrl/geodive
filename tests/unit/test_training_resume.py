"""Test image training resume plans, checkpoint selection, and output replacement."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from geodive.adapter import runner
from geodive.adapter.config import load_train_config
from run.cache import main as cache_main
from train.train import main


def test_resume_dry_run_needs_no_checkpoint(capsys):
    assert main(["--config", "train/config.yaml", "--resume", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["existing_output"] == "resume"


def test_resume_and_overwrite_are_mutually_exclusive(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--config", "train/config.yaml", "--resume", "--overwrite", "--dry-run"])
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_only_training_cli_accepts_resume(capsys):
    with pytest.raises(SystemExit) as error:
        cache_main(["--config", "run/configs/cache_image.yaml", "--resume", "--dry-run"])
    assert error.value.code == 2
    assert "unrecognized arguments: --resume" in capsys.readouterr().err


def test_text_resume_is_rejected_in_plan_and_runner():
    with pytest.raises(ValueError, match="resume: expected task image, got text"):
        main(["--config", "train/config_text.yaml", "--resume", "--dry-run"])
    with pytest.raises(ValueError, match="resume: expected task image, got text"):
        runner.execute(load_train_config("train/config_text.yaml"), "resume")


def test_resume_requires_last_checkpoint_before_loading(monkeypatch):
    config = load_train_config("train/config_smoke.yaml")
    monkeypatch.setattr(runner, "_build_module", lambda config: pytest.fail("model loaded"))
    with pytest.raises(ValueError) as error:
        runner.execute(config, "resume")
    assert str(error.value) == f"resume: expected checkpoint file, got {Path(config.output) / 'training/last.ckpt'}"


@pytest.mark.parametrize("mode", ["resume", "replace", "error"])
def test_training_passes_checkpoint_and_writes_export_mode(tmp_path, monkeypatch, mode):
    config = replace(load_train_config("train/config_smoke.yaml"), output=str(tmp_path / "train"))
    output = Path(config.output)
    (output / "training").mkdir(parents=True)
    checkpoint = output / "training/last.ckpt"
    checkpoint.write_bytes(b"fixture")
    if mode != "error":
        (output / "released.ckpt").write_bytes(b"fixture")
        (output / "resolved.json").write_text("{}")
    module = SimpleNamespace(model=Mock(), checkpoint_hparams={})
    trainer = Mock()
    export, write = Mock(), Mock()
    monkeypatch.setattr(runner, "_build_module", lambda config: module)
    monkeypatch.setattr(runner, "_build_data", lambda config, module: "data")
    monkeypatch.setattr(runner, "_trainer", lambda config, output: trainer)
    monkeypatch.setattr(runner, "_restore_best_state", lambda trainer, module: None)
    monkeypatch.setattr(runner, "export_model_state", export)
    monkeypatch.setattr(runner, "atomic_write", write)
    runner.execute(config, mode)
    trainer.fit.assert_called_once_with(
        module, datamodule="data", ckpt_path=str(checkpoint) if mode == "resume" else None
    )
    expected = "error" if mode == "error" else "replace"
    assert export.call_args.kwargs["mode"] == expected
    assert write.call_args.kwargs["mode"] == expected


def test_fresh_training_refuses_occupied_export(tmp_path, monkeypatch):
    config = replace(load_train_config("train/config_smoke.yaml"), output=str(tmp_path))
    (tmp_path / "released.ckpt").write_bytes(b"fixture")
    monkeypatch.setattr(runner, "_build_module", lambda config: pytest.fail("model loaded"))
    with pytest.raises(FileExistsError, match="output: expected absent artifact"):
        runner.execute(config, "error")

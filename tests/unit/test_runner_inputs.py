"""Check effective runner inputs and failures before expensive computation."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from geodive.adapter.config import load_train_config
from geodive.adapter.runner import _trainer_device, execute as train_execute
from geodive.bounds.fit import FitOptions
from geodive.bounds.targets import subtree_member_rows
from geodive.cache.text import build_text_cache
from geodive.comparisons import mechanisms
from geodive.comparisons.config import load_compare_config, validate_compare_config
from geodive.comparisons.runner import execute as compare_execute
from geodive.config import ConfigError, load_mapping, override_config
from geodive.descent import RunnerOptions, run_descent
from geodive.descent.runner import execute as descent_execute
from geodive.io import check_output_paths
from geodive.protocol import site_kfold
from geodive.rerank.config import load_rerank_config, validate_rerank_config
from geodive.rerank.runner import execute as rerank_execute
from geodive.script import run_script
from run.cache import main as cache_main
from run.compare import main as compare_main
from train.train import main as train_main

ROOT = Path(__file__).parents[2]
CONFIGS = ROOT / "run/configs"


@pytest.mark.parametrize("recipe", ["compare_mechanisms.yaml", "compare_mechanism_admissibility.yaml"])
def test_mechanism_epochs_are_explicit_positive_integers(recipe) -> None:
    config = load_compare_config(CONFIGS / recipe)
    assert load_mapping(CONFIGS / recipe)["parameters"]["epochs"] == FitOptions().epochs == 400
    for value in (0, -1, False, 1.5, "400"):
        with pytest.raises(ConfigError) as error:
            validate_compare_config(replace(config, parameters={**config.parameters, "epochs": value}))
        assert str(error.value) == f"parameters.epochs: expected positive integer, got {value}"
    parameters = dict(config.parameters)
    parameters.pop("epochs")
    with pytest.raises(ConfigError, match="parameters: expected keys"):
        validate_compare_config(replace(config, parameters=parameters))


def test_admissibility_recipe_reaches_head_fit(monkeypatch, comparison_data) -> None:
    config = load_compare_config(CONFIGS / "compare_mechanism_admissibility.yaml")
    fold = site_kfold(comparison_data.tree, comparison_data.arrays["gt"], k=2, seed=0)[0]
    request = mechanisms.MechanismRequest(comparison_data, None, config.parameters, "cpu", config.preset)

    def fit(*args, **kwargs):
        assert kwargs["options"].epochs == 400
        raise RuntimeError("fit reached")

    monkeypatch.setattr(mechanisms, "fit_head", fit)
    with pytest.raises(RuntimeError, match="fit reached"):
        mechanisms._head("sizeaware", request, fold, subtree_member_rows(comparison_data.tree))


@pytest.mark.parametrize(
    "device,accelerator,devices",
    [("cpu", "cpu", 1), ("cuda", "gpu", 1), ("cuda:0", "gpu", [0]), ("cuda:12", "gpu", [12])],
)
def test_training_device_selects_trainer_arguments(device, accelerator, devices) -> None:
    assert _trainer_device(device) == {"accelerator": accelerator, "devices": devices}


def test_training_device_rejects_malformed_values_before_loading(monkeypatch) -> None:
    config = load_train_config(ROOT / "train/config.yaml")

    def fail(*args, **kwargs):
        pytest.fail("model construction reached")

    monkeypatch.setattr("geodive.adapter.runner._build_module", fail)
    for device in ("", "mps", "cuda:", "cuda:-1", "cuda:+1", "cuda:1.0", "cuda:0:1", "cuda: 0", "cuda:١"):
        expected = f"device: expected cpu, cuda, or cuda:<index>, got {device!r}"
        with pytest.raises(ValueError, match=re.escape(expected)):
            _trainer_device(device)
        with pytest.raises(ValueError, match=re.escape(expected)):
            train_execute(replace(config, device=device), "error")


def test_descent_rejects_head_bundle_from_another_cache(comparison_data) -> None:
    options = RunnerOptions(mode="fixed", policies=("sizeaware",))
    bundle = SimpleNamespace(
        cache_identity={
            "identity": "other-cache",
            "n_nodes": len(comparison_data.tree.nodes),
            "n_queries": len(comparison_data.arrays["query_emb"]),
        },
    )
    with pytest.raises(ValueError) as error:
        run_descent(comparison_data, options, head_bundle=bundle)
    assert str(error.value) == "head_bundle.cache_identity.identity: expected synthetic, got other-cache"


@pytest.mark.parametrize(
    "recipe,field",
    [("cache_image.yaml", "seed"), ("text_cache_clip.yaml", "sampling_seed"), ("text_subset_s74.yaml", "subset_seed")],
)
def test_cache_seed_dry_run_reports_effective_sampling(recipe, field, capsys) -> None:
    args = ["--config", str(CONFIGS / recipe), "--dry-run"]
    for seed in (0, 17):
        assert cache_main([*args, "--seed", str(seed)]) == 0
        config = json.loads(capsys.readouterr().out)["config"]
        assert config["run_seed"] == config[field] == seed
    with pytest.raises(ConfigError, match="seed: expected non-negative integer, got -1"):
        cache_main([*args, "--seed", "-1"])


def test_comparison_cli_rejects_seed_override(capsys) -> None:
    with pytest.raises(SystemExit) as error:
        compare_main(["--config", str(CONFIGS / "compare_rl.yaml"), "--seed", "17", "--dry-run"])
    assert error.value.code == 2
    assert "unrecognized arguments: --seed 17" in capsys.readouterr().err


def test_training_cli_preserves_seed_override(capsys) -> None:
    for recipe in ("config.yaml", "config_text.yaml"):
        assert train_main(["--config", str(ROOT / "train" / recipe), "--seed", "17", "--dry-run"]) == 0
        assert json.loads(capsys.readouterr().out)["config"]["run_seed"] == 17


def test_seed_override_requires_a_non_negative_integer() -> None:
    config = load_train_config(ROOT / "train/config_text.yaml")
    for value in (-1, True, 1.5, "17"):
        with pytest.raises(ConfigError) as error:
            override_config(config, {"run_seed": value})
        assert str(error.value) == f"seed: expected non-negative integer, got {value}"


def test_output_check_is_read_only_and_only_rejects_error_mode(tmp_path) -> None:
    output = tmp_path / "result.json"
    records = tmp_path / "result.records.npz"
    records.write_bytes(b"occupied")
    with pytest.raises(FileExistsError) as error:
        check_output_paths((output, records), "error")
    assert str(error.value) == f"output: expected absent for mode error, got {records}"
    for mode in ("replace", "resume"):
        check_output_paths((output, records), mode)
    check_output_paths((output,), "error")
    assert not output.exists()
    assert records.read_bytes() == b"occupied"


@pytest.mark.parametrize(
    "runner,suffixes",
    [
        (descent_execute, (".json", ".records.npz", ".heads.pt")),
        (rerank_execute, (".json", ".records.npz", ".adaptive.records.npz", ".universes.npz")),
        (
            compare_execute,
            (".json", ".records.npz", ".heads.pt", ".bound_mats.npz", ".checkpoint.pt", ".queries.npz", ".trace.npz"),
        ),
        (build_text_cache, (".json", ".npz")),
    ],
)
def test_runners_reject_occupied_siblings_before_reading_inputs(tmp_path, runner, suffixes) -> None:
    config = SimpleNamespace(output=str(tmp_path / "result.paper.json"))
    for suffix in suffixes:
        path = tmp_path / f"result.paper{suffix}"
        path.write_bytes(b"occupied")
        with pytest.raises(FileExistsError) as error:
            runner(config, "error")
        assert str(error.value) == f"output: expected absent for mode error, got {path}"
        assert path.read_bytes() == b"occupied"
        path.unlink()


def test_dry_run_redacts_api_key_without_changing_executable_config(monkeypatch, capsys) -> None:
    credential = "scratch-server-token"
    monkeypatch.setenv("VLLM_API_KEY", credential)
    path = CONFIGS / "compare_zoomeye_llava.yaml"
    config = load_compare_config(path)
    assert compare_main(["--config", str(path), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert credential not in output
    assert json.loads(output)["config"]["parameters"]["api_key"] == "<redacted>"
    received = []
    for dry_run in (True, False):
        args = ["--config", str(path), *(["--dry-run"] if dry_run else [])]
        assert (
            run_script(
                lambda _: config,
                lambda value, mode: received.append(value),
                args,
                name="compare",
                description="Compare.",
            )
            == 0
        )
        assert config.parameters["api_key"] == credential
    assert received[0].parameters["api_key"] == credential
    assert credential not in capsys.readouterr().out


def test_rerank_width_errors_name_each_supplied_field() -> None:
    config = load_rerank_config(CONFIGS / "rerank_visited.yaml")
    for field in ("shortlist", "n_boot", "query_batch", "gallery_batch", "visited_batch", "candidate_batch"):
        for value in (0, -1, False, 1.5):
            with pytest.raises(ConfigError) as error:
                validate_rerank_config(replace(config, **{field: value}))
            assert str(error.value) == f"{field}: expected positive integer, got {value}"
    for index in range(len(config.k_values)):
        values = list(config.k_values)
        values[index] = 0
        with pytest.raises(ConfigError) as error:
            validate_rerank_config(replace(config, k_values=tuple(values)))
        assert str(error.value) == f"k_values[{index}]: expected positive integer, got 0"

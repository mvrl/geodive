"""Test strict environment expansion and typed stage validation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from geodive.config import (
    CacheConfig,
    ConfigError,
    DescentConfig,
    RerankConfig,
    apply_overrides,
    config_to_dict,
    load_stage_config,
)

ROOT = Path(__file__).parents[2]


def test_image_cache_uses_released_batch_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path))
    config = load_stage_config(ROOT / "eval/configs/cache_image.yaml", "cache")
    assert isinstance(config, CacheConfig)
    assert config.batch.size == 128


def test_loads_typed_config_and_derives_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "root"))
    config = load_stage_config(ROOT / "eval/configs/descent_router.yaml", "descent")
    assert isinstance(config, DescentConfig)
    assert config.paths.checkpoint_root == tmp_path / "root/checkpoints"
    assert config.paths.results_root == tmp_path / "root/results"
    assert config.preset == "image.router_all_arms"
    assert config.output == str(tmp_path / "root/results/descent/router_all_arms.json")


def test_tdm_paper_preset_uses_base_seed_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "root"))
    config = load_stage_config(
        ROOT / "eval/configs/descent_tdm_paper.yaml", "descent"
    )
    assert isinstance(config, DescentConfig)
    assert config.arms == ("tdm",)
    assert config.fit.seed_mode == "base"
    assert config.output == str(tmp_path / "root/results/descent/tdm_paper.json")


def test_optional_roots_override_derived_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_CKPT_ROOT", str(tmp_path / "ckpt"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "out"))
    config = load_stage_config(ROOT / "eval/configs/data_validate.yaml", "data")
    assert config.paths.checkpoint_root == tmp_path / "ckpt"
    assert config.paths.results_root == tmp_path / "out"


def test_unresolved_environment_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEODIVE_DATA_ROOT")
    with pytest.raises(ConfigError, match="environment.GEODIVE_DATA_ROOT"):
        load_stage_config(ROOT / "eval/configs/data_validate.yaml", "data")


def _write_variant(tmp_path: Path, source: str, update) -> Path:
    raw = yaml.safe_load((ROOT / source).read_text())
    update(raw)
    path = tmp_path / source
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_unknown_top_level_key_is_rejected(tmp_path: Path) -> None:
    path = _write_variant(tmp_path, "eval/configs/data_validate.yaml", lambda raw: raw.update({"mystery": 1}))
    with pytest.raises(ConfigError, match="known keys"):
        load_stage_config(path, "data")


def test_unknown_nested_key_is_rejected(tmp_path: Path) -> None:
    path = _write_variant(tmp_path, "eval/configs/data_validate.yaml", lambda raw: raw["run"].update({"queue": "gpu"}))
    with pytest.raises(ConfigError, match="config.run"):
        load_stage_config(path, "data")


def test_head_owned_fit_key_is_rejected(tmp_path: Path) -> None:
    def add_negative_count(raw) -> None:
        raw["fit"]["n_neg"] = 2

    path = _write_variant(tmp_path, "eval/configs/descent_router.yaml", add_negative_count)
    with pytest.raises(ConfigError, match="config.fit: expected known keys"):
        load_stage_config(path, "descent")


def test_base_seed_mode_is_restricted_to_tdm_only(tmp_path: Path) -> None:
    def select_base_mode(raw) -> None:
        raw["fit"]["seed_mode"] = "base"

    path = _write_variant(tmp_path, "eval/configs/descent_router.yaml", select_base_mode)
    with pytest.raises(ConfigError, match="tdm-only base seed mode"):
        load_stage_config(path, "descent")


def test_duplicate_yaml_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.yaml"
    path.write_text("schema_version: 1\nschema_version: 1\n")
    with pytest.raises(ConfigError, match="unique key"):
        load_stage_config(path, "data")


def test_stage_mismatch_and_unknown_experiment_fail(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="stage: expected data"):
        load_stage_config(ROOT / "eval/configs/descent_router.yaml", "data")
    path = _write_variant(tmp_path, "eval/configs/compare_vas.yaml", lambda raw: raw.update({"preset": "retired"}))
    with pytest.raises(ConfigError, match="preset: expected registered preset"):
        load_stage_config(path, "compare")


def test_common_overrides_only_change_run_and_output() -> None:
    config = load_stage_config(ROOT / "eval/configs/descent_router.yaml", "descent")
    updated = apply_overrides(
        config,
        {"output": "/tmp/out.npz", "seed": 9, "device": "cpu", "workers": 3},
    )
    assert updated.run == replace(config.run, seed=9, device="cpu", workers=3)
    assert updated.output == "/tmp/out.npz"
    assert updated.arms == config.arms


def test_relative_output_override_resolves_under_results_root() -> None:
    config = load_stage_config(ROOT / "eval/configs/descent_router.yaml", "descent")
    updated = apply_overrides(config, {"output": "custom/run.json"})
    assert updated.output == str(config.paths.results_root / "custom/run.json")


def test_stage_chain_uses_one_results_root(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "results"))
    cache = load_stage_config(ROOT / "eval/configs/cache_image.yaml", "cache")
    descent = load_stage_config(ROOT / "eval/configs/descent_router.yaml", "descent")
    rerank = load_stage_config(ROOT / "eval/configs/rerank_canonical.yaml", "rerank")
    assert cache.output == str(tmp_path / "results/caches/image")
    assert descent.cache == cache.output
    assert rerank.cache == cache.output
    assert rerank.records == str(tmp_path / "results/descent/budget_sweep.records.npz")
    assert rerank.adaptive_records == str(
        tmp_path / "results/descent/adaptive_maxsim.records.npz"
    )


def test_each_comparison_file_resolves_one_complete_experiment() -> None:
    config = load_stage_config(ROOT / "eval/configs/compare_vas.yaml", "compare")
    assert config.preset == "vas.paper_fullgrid"
    assert config.arm_spec == "vas"
    assert config.timed is True
    assert config.parameters["epochs"] == 30

    text_otm = load_stage_config(ROOT / "eval/configs/text_compare_otm_s74.yaml", "compare")
    assert text_otm.parameters["budget_fracs"] == [0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.50]
    assert text_otm.parameters["k_values"] == [1, 5, 10, 50]
    assert text_otm.parameters["quantile"] == 0.9

    text_rl = load_stage_config(ROOT / "eval/configs/text_compare_rl_s74.yaml", "compare")
    assert text_rl.parameters["k_values"] == [1, 5, 10, 25, 50, 100]


def test_every_descent_preset_matches_frozen_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", "/data")
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", "/results")
    expected = json.loads((ROOT / "tests/fixtures/descent_presets.json").read_text())
    fields = tuple(next(iter(expected.values())))
    actual = {}
    paths = {
        "image.router_all_arms": "descent_router.yaml",
        "image.budget_sweep": "descent_budget_sweep.yaml",
        "image.adaptive_fine": "descent_adaptive.yaml",
        "image.adaptive_maxsim": "descent_adaptive_maxsim.yaml",
        "image.mechanism_arms": "descent_mechanisms.yaml",
        "image.direct_l2_control": "descent_controls.yaml",
        "image.tdm_paper": "descent_tdm_paper.yaml",
    }
    for preset in expected:
        resolved = config_to_dict(load_stage_config(ROOT / "eval/configs" / paths[preset], "descent"))
        actual[preset] = {name: resolved[name] for name in fields}
    assert actual == expected


@pytest.mark.parametrize(
    "preset", ("paper.canonical", "paper.visited", "paper.adaptive", "paper.exhaustive"),
)
def test_every_rerank_preset_resolves(tmp_path: Path, preset: str) -> None:
    names = {value: value.removeprefix("paper.") for value in (
        "paper.canonical", "paper.visited", "paper.adaptive", "paper.exhaustive",
    )}
    path = ROOT / "eval/configs" / f"rerank_{names[preset]}.yaml"
    config = load_stage_config(path, "rerank")
    assert isinstance(config, RerankConfig)
    assert config.preset == preset
    assert config.shortlist == 200
    assert config.allow_tf32 is False


def test_unknown_rerank_universe_fails_before_loading_data(tmp_path: Path) -> None:
    def update(raw) -> None:
        raw["candidate_universes"] = ["mixed"]

    path = _write_variant(tmp_path, "eval/configs/rerank_canonical.yaml", update)
    with pytest.raises(ConfigError, match="candidate_universes: expected registered names"):
        load_stage_config(path, "rerank")

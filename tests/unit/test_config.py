"""Test strict environment expansion and typed stage validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from geodive.config import (
    CacheConfig,
    ConfigError,
    DescentConfig,
    apply_overrides,
    load_stage_config,
)

ROOT = Path(__file__).parents[2]


def test_image_cache_uses_released_batch_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path))
    config = load_stage_config(ROOT / "configs/cache.yaml", "cache")
    assert isinstance(config, CacheConfig)
    assert config.batch.size == 128


def test_loads_typed_config_and_derives_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "root"))
    config = load_stage_config(ROOT / "configs/descent.yaml", "descent")
    assert isinstance(config, DescentConfig)
    assert config.paths.checkpoint_root == tmp_path / "root/checkpoints"
    assert config.paths.results_root == tmp_path / "root/results"
    assert config.preset == "image.router_all_arms"
    assert config.output == str(tmp_path / "root/results/descent/router_all_arms.json")


def test_tdm_paper_preset_uses_base_seed_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "root"))
    config = load_stage_config(
        ROOT / "configs/descent.yaml", "descent", "image.tdm_paper"
    )
    assert isinstance(config, DescentConfig)
    assert config.arms == ("tdm",)
    assert config.fit.seed_mode == "base"
    assert config.output == str(tmp_path / "root/results/descent/tdm_paper.json")


def test_optional_roots_override_derived_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEODIVE_CKPT_ROOT", str(tmp_path / "ckpt"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "out"))
    config = load_stage_config(ROOT / "configs/data.yaml", "data")
    assert config.paths.checkpoint_root == tmp_path / "ckpt"
    assert config.paths.results_root == tmp_path / "out"


def test_unresolved_environment_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEODIVE_DATA_ROOT")
    with pytest.raises(ConfigError, match="environment.GEODIVE_DATA_ROOT"):
        load_stage_config(ROOT / "configs/data.yaml", "data")


def _write_variant(tmp_path: Path, source: str, update) -> Path:
    raw = yaml.safe_load((ROOT / source).read_text())
    update(raw)
    path = tmp_path / source
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def test_unknown_top_level_key_is_rejected(tmp_path: Path) -> None:
    path = _write_variant(tmp_path, "configs/data.yaml", lambda raw: raw.update({"mystery": 1}))
    with pytest.raises(ConfigError, match="known keys"):
        load_stage_config(path, "data")


def test_unknown_nested_key_is_rejected(tmp_path: Path) -> None:
    path = _write_variant(tmp_path, "configs/data.yaml", lambda raw: raw["run"].update({"queue": "gpu"}))
    with pytest.raises(ConfigError, match="config.run"):
        load_stage_config(path, "data")


def test_head_owned_fit_key_is_rejected(tmp_path: Path) -> None:
    def add_negative_count(raw) -> None:
        raw["presets"][raw["preset"]]["fit"]["n_neg"] = 2

    path = _write_variant(tmp_path, "configs/descent.yaml", add_negative_count)
    with pytest.raises(ConfigError, match="config.fit: expected known keys"):
        load_stage_config(path, "descent")


def test_base_seed_mode_is_restricted_to_tdm_only(tmp_path: Path) -> None:
    def select_base_mode(raw) -> None:
        raw["presets"][raw["preset"]]["fit"]["seed_mode"] = "base"

    path = _write_variant(tmp_path, "configs/descent.yaml", select_base_mode)
    with pytest.raises(ConfigError, match="tdm-only base seed mode"):
        load_stage_config(path, "descent")


def test_duplicate_yaml_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.yaml"
    path.write_text("schema_version: 1\nschema_version: 1\n")
    with pytest.raises(ConfigError, match="unique key"):
        load_stage_config(path, "data")


def test_stage_mismatch_and_unknown_preset_fail(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="stage: expected data"):
        load_stage_config(ROOT / "configs/descent.yaml", "data")
    path = _write_variant(tmp_path, "configs/compare.yaml", lambda raw: raw.update({"preset": "retired"}))
    with pytest.raises(ConfigError, match="maintained preset"):
        load_stage_config(path, "compare")
    path = _write_variant(tmp_path, "configs/descent.yaml", lambda raw: raw.update({"preset": "missing"}))
    with pytest.raises(ConfigError, match="expected one of"):
        load_stage_config(path, "descent")


def test_common_overrides_only_change_run_and_output() -> None:
    config = load_stage_config(ROOT / "configs/descent.yaml", "descent")
    updated = apply_overrides(
        config,
        {"output": "/tmp/out.npz", "seed": 9, "device": "cpu", "workers": 3},
    )
    assert updated.run == replace(config.run, seed=9, device="cpu", workers=3)
    assert updated.output == "/tmp/out.npz"
    assert updated.arms == config.arms

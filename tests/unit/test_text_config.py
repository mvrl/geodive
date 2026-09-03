"""Test typed text-stage presets and fixed scientific parameters."""

from __future__ import annotations

from pathlib import Path

import pytest

from geodive.config import CompareConfig, DescentConfig, RerankConfig, load_stage_config
from geodive.stages import cache as cache_stage
from geodive.stages import train as train_stage
from geodive.text_config import (
    CaptionDataConfig,
    CaptionExampleConfig,
    CaptionMergeConfig,
    TextCacheConfig,
    TextContextConfig,
    TextReportConfig,
    TextSubsetConfig,
    TextTrainConfig,
)

ROOT = Path(__file__).parents[2]


@pytest.fixture(autouse=True)
def deployment_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "results"))


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("text.captions", CaptionDataConfig),
        ("text.caption_merge", CaptionMergeConfig),
        ("text.context", TextContextConfig),
        ("text.caption_example", CaptionExampleConfig),
    ],
)
def test_data_text_presets_are_typed(preset: str, expected: type) -> None:
    config = load_stage_config(ROOT / "configs/data_text.yaml", "data", preset)
    assert isinstance(config, expected)


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("text.adapted", TextCacheConfig),
        ("text.subset_s74", TextSubsetConfig),
        ("text.clip", TextCacheConfig),
        ("text.openclip", TextCacheConfig),
        ("text.remoteclip", TextCacheConfig),
        ("text.georsclip", TextCacheConfig),
        ("text.siglip2", TextCacheConfig),
    ],
)
def test_cache_text_presets_are_typed(preset: str, expected: type) -> None:
    config = load_stage_config(ROOT / "configs/cache_text.yaml", "cache", preset)
    assert isinstance(config, expected)


def test_text_training_recipe_is_fixed() -> None:
    config = load_stage_config(ROOT / "configs/train_text.yaml", "train")
    assert isinstance(config, TextTrainConfig)
    assert (config.lora.rank, config.lora.alpha) == (16, 32.0)
    assert config.lora.targets == ("q_proj", "k_proj", "v_proj", "out_proj", "c_fc", "c_proj")
    assert (config.trainer.epochs, config.trainer.batch_size) == (8, 48)
    assert config.optimizer.learning_rate == 2e-4


@pytest.mark.parametrize("preset", ["text.gallery_s74_ext", "text.ablation_s74", "text.adaptive_s74", "text.tower_s74"])
def test_descent_text_presets_validate(preset: str) -> None:
    config = load_stage_config(ROOT / "configs/descent_text.yaml", "descent", preset)
    assert isinstance(config, DescentConfig)
    assert 50 in config.k_values
    if preset != "text.gallery_s74_ext":
        assert 100 in config.k_values or preset == "text.ablation_s74"


def test_extended_text_descent_grid_is_exact() -> None:
    config = load_stage_config(ROOT / "configs/descent_text.yaml", "descent", "text.gallery_s74_ext")
    assert config.arms == (
        "cosine", "direct_pinball", "sizeaware", "oracle",
    )
    assert config.budget_pcts == (2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 50.0)
    assert config.k_values == (1, 5, 10, 50)
    assert config.record_mode == "visited_csr"


def test_text_rerank_replays_plain_cosine_without_patch_tokens() -> None:
    config = load_stage_config(
        ROOT / "configs/rerank_text.yaml", "rerank", "text.gallery_s74_ext",
    )
    assert isinstance(config, RerankConfig)
    assert config.candidate_universes == ("visited",)
    assert config.patch_cache == ""
    assert config.records == str(config.paths.results_root / "descent/gallery_s74_ext.records.npz")


def test_comparison_and_report_text_presets_are_typed() -> None:
    otm = load_stage_config(ROOT / "configs/compare_text.yaml", "compare", "otm.text_s74")
    pointer = load_stage_config(ROOT / "configs/compare_text.yaml", "compare", "rl_pointer.text_s74")
    report = load_stage_config(ROOT / "configs/report_text.yaml", "report")
    assert isinstance(otm, CompareConfig) and otm.parameters["quantile"] == 0.9
    assert otm.parameters["rounds"] == 3
    assert isinstance(pointer, CompareConfig) and pointer.parameters["bc_epochs"] == 30
    assert isinstance(report, TextReportConfig) and report.expected_queries == 4522
    assert otm.output == str(otm.paths.results_root / "compare/otm_text_s74.json")
    assert pointer.output == str(pointer.paths.results_root / "compare/rlp_cells")
    assert report.input_root == str(report.paths.results_root / "compare")
    assert report.output == str(report.paths.results_root / "report/rlp_text_s74.json")


def test_generic_train_executor_dispatches_text_config(monkeypatch) -> None:
    config = load_stage_config(ROOT / "configs/train_text.yaml", "train")
    calls = []
    monkeypatch.setattr(train_stage, "train_text_adapter", lambda value, mode: calls.append((value, mode)))
    train_stage._execute(config, "error")
    assert calls == [(config, "error")]


@pytest.mark.parametrize("preset", ["text.adapted", "text.subset_s74"])
def test_generic_cache_executor_dispatches_text_configs(monkeypatch, preset: str) -> None:
    config = load_stage_config(ROOT / "configs/cache_text.yaml", "cache", preset)
    calls = []
    function = "build_text_cache" if isinstance(config, TextCacheConfig) else "build_cache_subset"
    monkeypatch.setattr(cache_stage, function, lambda value, mode: calls.append((value, mode)))
    cache_stage._execute(config, "error")
    assert calls == [(config, "error")]

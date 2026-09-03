"""Test typed text-stage recipes and fixed scientific parameters."""

from __future__ import annotations

from pathlib import Path

import pytest

from geodive.adapter import runner as train_runner
from geodive.cache import runner as cache_runner
from geodive.cache_config import load_cache_config
from geodive.compare_config import CompareConfig, load_compare_config
from geodive.descent_config import DescentConfig, load_descent_config
from geodive.io import roots
from geodive.report_config import load_report_config
from geodive.rerank_config import RerankConfig, load_rerank_config
from geodive.text_config import (
    CaptionDataConfig,
    CaptionExampleConfig,
    CaptionGenerationOptions,
    CaptionMergeConfig,
    CaptionModelOptions,
    CaptionShardOptions,
    TextCacheConfig,
    TextContextConfig,
    TextReportConfig,
    TextSubsetConfig,
    TextTrainConfig,
)
from geodive.train_config import load_train_config
from eval import cache as cache_entry

ROOT = Path(__file__).parents[2]


@pytest.fixture(autouse=True)
def deployment_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "results"))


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
def test_cache_text_recipes_are_typed(preset: str, expected: type) -> None:
    name = "text_subset_s74.yaml" if preset == "text.subset_s74" else (
        f"text_cache_{preset.removeprefix('text.')}.yaml"
    )
    config = load_cache_config(ROOT / "eval/configs" / name)
    assert isinstance(config, expected)


def test_text_training_recipe_is_fixed() -> None:
    config = load_train_config(ROOT / "train/config_text.yaml")
    assert isinstance(config, TextTrainConfig)
    assert (config.lora.rank, config.lora.alpha) == (16, 32.0)
    assert config.lora.targets == ("q_proj", "k_proj", "v_proj", "out_proj", "c_fc", "c_proj")
    assert (config.trainer.epochs, config.trainer.batch_size) == (8, 48)
    assert config.optimizer.learning_rate == 2e-4


@pytest.mark.parametrize("preset", ["text.gallery_s74_ext", "text.ablation_s74", "text.adaptive_s74", "text.tower_s74"])
def test_descent_text_presets_validate(preset: str) -> None:
    names = {
        "text.gallery_s74_ext": "text_descent_gallery_s74.yaml",
        "text.ablation_s74": "text_descent_ablation_s74.yaml",
        "text.adaptive_s74": "text_descent_adaptive_s74.yaml",
        "text.tower_s74": "text_descent_tower_s74.yaml",
    }
    config = load_descent_config(ROOT / "eval/configs" / names[preset])
    assert isinstance(config, DescentConfig)
    assert 50 in config.k_values
    if preset != "text.gallery_s74_ext":
        assert 100 in config.k_values or preset == "text.ablation_s74"


def test_extended_text_descent_grid_is_exact() -> None:
    config = load_descent_config(ROOT / "eval/configs/text_descent_gallery_s74.yaml")
    assert config.arms == (
        "cosine", "direct_pinball", "sizeaware", "oracle",
    )
    assert config.budget_pcts == (2.0, 5.0, 10.0, 15.0, 25.0, 40.0, 50.0)
    assert config.k_values == (1, 5, 10, 50)
    assert config.record_mode == "visited_csr"


def test_text_rerank_replays_plain_cosine_without_patch_tokens() -> None:
    config = load_rerank_config(ROOT / "eval/configs/text_rerank_gallery_s74.yaml")
    assert isinstance(config, RerankConfig)
    assert config.candidate_universes == ("visited",)
    assert config.patch_cache == ""
    assert config.records == str(roots().results / "descent/gallery_s74_ext.records.npz")


def test_comparison_and_report_text_presets_are_typed() -> None:
    otm = load_compare_config(ROOT / "eval/configs/text_compare_otm_s74.yaml")
    pointer = load_compare_config(ROOT / "eval/configs/text_compare_rl_s74.yaml")
    report = load_report_config(ROOT / "paper/configs/tables_text.yaml")
    assert isinstance(otm, CompareConfig) and otm.parameters["quantile"] == 0.9
    assert otm.parameters["rounds"] == 3
    assert isinstance(pointer, CompareConfig) and pointer.parameters["bc_epochs"] == 30
    assert isinstance(report, TextReportConfig) and report.expected_queries == 4522
    assert otm.output == str(roots().results / "compare/otm_text_s74.json")
    assert pointer.output == str(roots().results / "compare/rlp_cells")
    assert report.input_root == str(roots().results / "compare")
    assert report.output == str(roots().results / "report/rlp_text_s74.json")


def test_generic_train_executor_dispatches_text_config(monkeypatch) -> None:
    config = load_train_config(ROOT / "train/config_text.yaml")
    calls = []
    monkeypatch.setattr(train_runner, "train_text_adapter", lambda value, mode: calls.append((value, mode)))
    train_runner.execute(config, "error")
    assert calls == [(config, "error")]


@pytest.mark.parametrize("preset", ["text.adapted", "text.subset_s74"])
def test_generic_cache_executor_dispatches_text_configs(monkeypatch, preset: str) -> None:
    name = "text_cache_adapted.yaml" if preset == "text.adapted" else "text_subset_s74.yaml"
    config = load_cache_config(ROOT / "eval/configs" / name)
    calls = []
    function = "build_text_cache" if isinstance(config, TextCacheConfig) else "build_cache_subset"
    monkeypatch.setattr(cache_runner, function, lambda value, mode: calls.append((value, mode)))
    cache_runner.execute(config, "error")
    assert calls == [(config, "error")]


def test_every_accepted_text_data_config_has_a_real_executor(monkeypatch) -> None:
    header = {"run_id": "test", "run_seed": 0, "device": "cpu", "output": "out"}
    configs = [
        CaptionDataConfig(
            **header, mode="captions", sample_manifest="sample.json",
            instance_metadata="instances.npz", context="context.npz", tiles="tiles.parquet",
            dataset="dataset", tag_vocab="tags.pt",
            model=CaptionModelOptions("model", 1, 1024, 0.5),
            generation=CaptionGenerationOptions(
                "v8_terse_exemplars", 8, 0.0, 1.0, 1, 0.3, 16,
            ),
            shard=CaptionShardOptions(1, 0, 4),
        ),
        CaptionMergeConfig(**header, mode="caption_merge", inputs=("*.parquet",), identity_column="id"),
        TextContextConfig(
            **header, mode="context", workers=0, tile_ids="tiles.txt",
            settlement_raster="settlement.tif", landcover_root="worldcover",
            max_cells=64, skip_landcover=False,
        ),
        CaptionExampleConfig(
            **header, mode="caption_example", captions="captions.parquet",
            instance_metadata="instances.npz", tiles="tiles.parquet", dataset="dataset",
            example_ids=(1, 2), padding_fraction=0.3, min_padding_pixels=16,
            wrap=40, dpi=100,
        ),
    ]
    calls = []
    names = (
        "generate_caption_corpus", "merge_caption_shards",
        "build_text_context", "render_caption_examples",
    )
    for name in names:
        monkeypatch.setattr(
            cache_runner, name,
            lambda config, mode, selected=name: calls.append((selected, config, mode)),
        )
    for config in configs:
        cache_entry._execute(config, "error")
    assert [(name, mode) for name, _, mode in calls] == [
        (name, "error") for name in names
    ]

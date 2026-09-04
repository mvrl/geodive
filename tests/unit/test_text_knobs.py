"""Test supported text-stage knobs and their shipped values."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch.nn as nn

from geodive.adapter.config import load_train_config
from geodive.adapter.openclip_lora import apply_lora, merge_lora, split_attention
from geodive.cache.config import load_cache_config
from geodive.config import ConfigError
from geodive.text_config import (
    TextReportConfig,
    TextSubsetConfig,
    TextTrainConfig,
    validate_text_config,
)

ROOT = Path(__file__).parents[2]
SHIPPED_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "c_fc", "c_proj")


class _Mlp(nn.Module):
    """Provide the two OpenCLIP MLP projection names."""

    def __init__(self) -> None:
        super().__init__()
        self.c_fc = nn.Linear(4, 8)
        self.c_proj = nn.Linear(8, 4)


class _Block(nn.Module):
    """Provide one OpenCLIP-style transformer block."""

    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(4, 2)
        self.mlp = _Mlp()


def _subset(seed: int) -> TextSubsetConfig:
    config = load_cache_config(ROOT / "run/configs/text_subset_s74.yaml")
    assert isinstance(config, TextSubsetConfig)
    return replace(config, subset_seed=seed)


def _train(targets: tuple[str, ...]) -> TextTrainConfig:
    config = load_train_config(ROOT / "train/config_text.yaml")
    assert isinstance(config, TextTrainConfig)
    return replace(config, lora=replace(config.lora, targets=targets))


def _report(cells_dir: str) -> TextReportConfig:
    return TextReportConfig(
        run_id="report-text",
        run_seed=0,
        device="cpu",
        output="report/rlp_text_s74.json",
        mode="rlp_text",
        input_root="results:compare",
        cells_dir=cells_dir,
        seeds=(0,),
        folds=(0,),
        budget_pcts=(5.0,),
        expected_queries=4522,
    )


def test_cells_dir_accepts_one_path_segment() -> None:
    validate_text_config(_report("rlp_cells"))
    for rejected in ("", "a/b", ".", ".."):
        with pytest.raises(ConfigError, match="cells_dir: expected a single non-empty path segment"):
            validate_text_config(_report(rejected))


def test_subset_seed_accepts_non_negative_integers() -> None:
    validate_text_config(_subset(7))
    with pytest.raises(ConfigError, match="subset_seed: expected non-negative integer"):
        validate_text_config(_subset(-1))


def test_lora_targets_accept_non_empty_unique_suffixes() -> None:
    validate_text_config(_train(("q_proj", "v_proj")))
    with pytest.raises(ConfigError, match="lora.targets: expected unique suffixes"):
        validate_text_config(_train(("q_proj", "q_proj")))
    with pytest.raises(ConfigError, match="lora.targets: expected non-empty list"):
        validate_text_config(_train(()))


def test_merge_lora_uses_configured_target_count() -> None:
    blocks = [_Block(), _Block()]
    assert split_attention(blocks) == 2
    assert apply_lora(blocks, rank=2, alpha=4.0, targets=("q_proj", "v_proj")) == 4
    assert merge_lora(blocks) == 4


def test_shipped_text_knob_values_are_unchanged() -> None:
    subset = load_cache_config(ROOT / "run/configs/text_subset_s74.yaml")
    train = load_train_config(ROOT / "train/config_text.yaml")
    assert isinstance(subset, TextSubsetConfig)
    assert isinstance(train, TextTrainConfig)
    assert subset.subset_seed == 0
    assert train.lora.targets == SHIPPED_TARGETS

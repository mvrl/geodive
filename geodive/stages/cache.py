"""Dispatch the cache stage."""

from __future__ import annotations

import argparse
from pathlib import Path

from geodive.adapter.encoders import CheckpointEncoder
from geodive.cache.image import build_image_cache
from geodive.cache.patches import build_patch_cache
from geodive.cache.schema import validate_bound_cache
from geodive.cache.subset import build_cache_subset
from geodive.cache.text import build_text_cache
from geodive.config import CacheConfig
from geodive.data.evalset import (
    build_dense20k_evalset,
    build_smoke_evalset,
    load_dense20k_imagery,
)
from geodive.stages import validate_or_raise
from geodive.text_config import TextCacheConfig, TextSubsetConfig


def _checkpoint_path(config: CacheConfig) -> Path:
    value = config.encoder
    if value.startswith("result:"):
        return config.paths.results_root / value.removeprefix("result:")
    path = Path(value)
    return path if path.is_absolute() else config.paths.checkpoint_root / path


def _source_cache(config: CacheConfig) -> Path:
    path = Path(config.source_cache)
    return path if path.is_absolute() else config.paths.data_root / path


def _evalset(config: CacheConfig):
    if config.dataset == "smoke":
        return build_smoke_evalset(config.run.seed)
    if config.dataset != "dense20k":
        raise ValueError(f"dataset: expected dense20k or smoke, got {config.dataset!r}")
    root = config.paths.data_root / "dense20k"
    imagery = load_dense20k_imagery(root / "imagery")
    return build_dense20k_evalset(
        imagery, root / "instances/inst_metadata.npz",
        tag_vocab=root / "instances/tag_vocab.pt",
        crop_padding=config.crop.padding, min_pad_px=config.crop.min_pixels,
    )


def _execute(config: CacheConfig | TextCacheConfig | TextSubsetConfig, mode: str) -> None:
    if isinstance(config, TextCacheConfig):
        build_text_cache(config, mode)
        return
    if config.mode == "subset":
        if not isinstance(config, TextSubsetConfig):
            raise ValueError(f"mode: expected n_sites and subset_seed for subset, got {type(config).__name__}")
        build_cache_subset(config, mode)
        return
    output = Path(config.output)
    if config.ordering != "gallery_then_query":
        raise ValueError(f"ordering: expected gallery_then_query, got {config.ordering!r}")
    if config.crop.fill != "normalization_mean":
        raise ValueError(f"crop.fill: expected normalization_mean, got {config.crop.fill!r}")
    if config.batch.size <= 0 or config.batch.workers < 0:
        raise ValueError(f"batch: expected positive size and non-negative workers, got {(config.batch.size, config.batch.workers)!r}")
    if config.mode == "patch" and not config.source_cache:
        raise ValueError("source_cache: expected non-empty path for patch, got empty")
    evalset = _evalset(config)
    encoder = CheckpointEncoder(str(_checkpoint_path(config)), device=config.run.device)
    if config.mode == "image":
        build_image_cache(
            evalset, encoder, output, batch_size=config.batch.size,
            workers=config.batch.workers, mode=mode,
        )
        return
    if config.mode == "patch":
        source = validate_bound_cache(_source_cache(config))
        write_mode = "replace" if mode == "replace" else mode
        build_patch_cache(
            evalset, encoder, source, output, batch_size=config.batch.size,
            workers=config.batch.workers, mode=write_mode,
        )
        return
    raise ValueError(f"mode: expected image, patch, or subset, got {config.mode!r}")


def run(args: argparse.Namespace) -> int:
    """Build one ordered image, patch, or subset cache."""
    return validate_or_raise("cache", args, _execute)

"""Define and load typed data and cache configurations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from geodive.config import ConfigError, ScriptConfig, load_mapping, load_typed_config
from geodive.train_config import CaptionOptions, CropOptions, DatasetRefs

CACHE_DEFAULTS = {
    "crop": {"padding": 0.15, "min_pixels": 4, "fill": "normalization_mean"},
    "ordering": "gallery_then_query",
    "batch": {"size": 128, "workers": 8},
    "source_cache": "",
}


@dataclass(frozen=True)
class BatchOptions:
    """Configure cache batches."""

    size: int
    workers: int


@dataclass(frozen=True, kw_only=True)
class DataConfig(ScriptConfig):
    """Configure source-data validation."""

    mode: str
    datasets: DatasetRefs
    captions: CaptionOptions


@dataclass(frozen=True, kw_only=True)
class CacheConfig(ScriptConfig):
    """Configure image or patch cache construction."""

    mode: str
    encoder: str
    dataset: str
    crop: CropOptions
    ordering: str
    batch: BatchOptions
    source_cache: str


def load_cache_config(path: str | Path) -> ScriptConfig:
    """Load one data, image-cache, or text-cache recipe."""
    raw = load_mapping(path)
    mode = raw.get("mode")
    if mode in {"captions", "caption_merge", "context", "caption_example"}:
        from geodive.text_config import text_data_type, validate_text_config

        config = load_typed_config(path, text_data_type(str(mode)))
        validate_text_config(config)
        return config
    if mode == "text":
        from geodive.text_config import TextCacheConfig, validate_text_config

        config = load_typed_config(path, TextCacheConfig)
        validate_text_config(config)
        return config
    if mode == "subset" and "n_sites" in raw:
        from geodive.text_config import TextSubsetConfig, validate_text_config

        config = load_typed_config(path, TextSubsetConfig)
        validate_text_config(config)
        return config
    config_type = DataConfig if mode == "validate" else CacheConfig
    defaults = CACHE_DEFAULTS if config_type is CacheConfig else None
    config = load_typed_config(path, config_type, defaults=defaults)
    if isinstance(config, CacheConfig) and config.mode not in {"image", "patch"}:
        raise ConfigError(f"mode: expected image or patch, got {config.mode}")
    return config


__all__ = ["BatchOptions", "CacheConfig", "DataConfig", "load_cache_config"]

"""Define and load typed data and cache configurations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from geodive.config import ConfigError, ScriptConfig, load_mapping, load_typed_config, validate_positive_integer
from geodive.adapter.config import CropOptions, DatasetRefs

CACHE_DEFAULTS = {
    "crop": {"padding": 0.15, "min_pixels": 4},
    "batch": {"size": 128, "workers": 8},
    "source_cache": "",
    "dataset_options": {},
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


@dataclass(frozen=True, kw_only=True)
class CacheConfig(ScriptConfig):
    """Configure image or patch cache construction."""

    mode: str
    encoder: str | Mapping[str, Any]
    dataset: str
    num_queries: int | None
    seed: int
    min_pixel_area: int
    gallery_size: int | None
    tile_px: int
    tag_vocab: str | None
    crop: CropOptions
    batch: BatchOptions
    source_cache: str
    dataset_options: Mapping[str, Any] = field(default_factory=dict)


def _validate_dataset(value: str) -> None:
    """Require a registered dataset or one directory name below the data root."""
    from geodive.data.gallery import cache_evalset_factory

    if cache_evalset_factory(value) is not None:
        return
    parts = PurePosixPath(value).parts
    if not value or len(parts) != 1 or parts[0] in {".", ".."} or PurePosixPath(value).is_absolute():
        raise ConfigError(f"dataset: expected a registered dataset or a directory name, got {value!r}")


def load_cache_config(path: str | Path) -> ScriptConfig:
    """Load one data, image-cache, or text-cache recipe."""
    raw = load_mapping(path)
    mode = raw.get("mode")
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
    if isinstance(config, CacheConfig):
        from geodive.data.gallery import validate_dataset_options

        _validate_dataset(config.dataset)
        validate_dataset_options(config.dataset, config.dataset_options)
        if isinstance(config.encoder, Mapping) and config.encoder.get("type") == "checkpoint":
            validate_positive_integer("encoder.image_size", config.encoder.get("image_size", 224))
    return config


__all__ = ["BatchOptions", "CacheConfig", "DataConfig", "load_cache_config"]

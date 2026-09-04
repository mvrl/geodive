"""Define and load typed data and cache configurations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from geodive.config import ConfigError, ScriptConfig, load_mapping, load_typed_config
from geodive.adapter.config import CropOptions, DatasetRefs

CACHE_DEFAULTS = {
    "crop": {"padding": 0.15, "min_pixels": 4},
    "batch": {"size": 128, "workers": 8},
    "source_cache": "",
    "smoke_depth": 1,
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
    encoder: str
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
    smoke_depth: int = 1


def _validate_dataset(value: str) -> None:
    """Reject a dataset that does not name one directory below the data root.

    The name is joined to the data root, so anything that could climb out of it
    or address another location has to fail here rather than at open time.
    """
    if value == "smoke":
        return
    parts = PurePosixPath(value).parts
    if not value or len(parts) != 1 or parts[0] in {".", ".."} or PurePosixPath(value).is_absolute():
        raise ConfigError(f"dataset: expected smoke or one directory name, got {value!r}")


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
        _validate_dataset(config.dataset)
        if config.smoke_depth < 1:
            raise ConfigError(
                f"smoke_depth: expected positive integer, got {config.smoke_depth}"
            )
        if config.dataset != "smoke" and config.smoke_depth != 1:
            raise ConfigError(
                f"smoke_depth: expected 1 for a dataset directory, got {config.smoke_depth}"
            )
    return config


__all__ = ["BatchOptions", "CacheConfig", "DataConfig", "load_cache_config"]

"""Build image, patch, text, and subset caches."""

from __future__ import annotations

from pathlib import Path

from geodive.adapter.encoders import CheckpointEncoder, build_encoder
from geodive.cache.image import build_image_cache
from geodive.cache.patches import build_patch_cache
from geodive.cache.schema import validate_bound_cache
from geodive.cache.subset import build_cache_subset
from geodive.cache.text import build_text_cache
from geodive.cache.config import CacheConfig, _validate_dataset
from geodive.data.gallery import (
    build_evalset,
    cache_evalset_factory,
    load_tiled_imagery,
    validate_dataset_options,
)
from geodive.io import roots
from geodive.text_config import (
    TextCacheConfig,
    TextSubsetConfig,
)


def _encoder(config: CacheConfig):
    if isinstance(config.encoder, str):
        path = Path(config.encoder)
        checkpoint = path if path.is_absolute() else roots().checkpoints / path
        spec = {"type": "checkpoint", "checkpoint": str(checkpoint)}
    else:
        spec = {key: value for key, value in config.encoder.items() if value != ""}
    encoder_type = spec.get("type")
    if config.mode == "patch" and encoder_type != "checkpoint":
        raise ValueError(f"encoder: expected a checkpoint encoder for patch, got {encoder_type}")
    encoder = build_encoder(spec, device=config.device)
    if config.mode == "patch" and not isinstance(encoder, CheckpointEncoder):
        raise ValueError(f"encoder: expected a checkpoint encoder for patch, got {type(encoder).__name__}")
    return encoder


def _source_cache(config: CacheConfig) -> Path:
    path = Path(config.source_cache)
    return path if path.is_absolute() else roots().data / path


def _evalset(config: CacheConfig):
    """Build an evaluation set from a registered dataset or a directory."""
    _validate_dataset(config.dataset)
    validate_dataset_options(config.dataset, config.dataset_options)
    factory = cache_evalset_factory(config.dataset)
    if factory is not None:
        return factory(config)
    root = roots().data / config.dataset
    if not root.is_dir():
        raise ValueError(f"dataset: expected a registered dataset or a directory name, got {config.dataset!r}")
    imagery = load_tiled_imagery(root / "imagery")
    return build_evalset(
        imagery,
        root / "instances/inst_metadata.npz",
        tag_vocab=config.tag_vocab,
        num_queries=config.num_queries,
        seed=config.seed,
        min_pixel_area=config.min_pixel_area,
        gallery_size=config.gallery_size,
        tile_px=config.tile_px,
        crop_padding=config.crop.padding,
        min_pad_px=config.crop.min_pixels,
        name=config.dataset,
    )


def execute(
    config: CacheConfig | TextCacheConfig | TextSubsetConfig,
    write_mode: str,
) -> None:
    if isinstance(config, TextCacheConfig):
        build_text_cache(config, write_mode)
        return
    if config.mode == "subset":
        if not isinstance(config, TextSubsetConfig):
            raise ValueError(f"mode: expected n_sites and subset_seed for subset, got {type(config).__name__}")
        build_cache_subset(config, write_mode)
        return
    output = Path(config.output)
    if config.batch.size <= 0 or config.batch.workers < 0:
        raise ValueError(
            f"batch: expected positive size and non-negative workers, got {(config.batch.size, config.batch.workers)!r}"
        )
    if config.mode == "patch" and not config.source_cache:
        raise ValueError("source_cache: expected non-empty path for patch, got empty")
    encoder = _encoder(config)
    evalset = _evalset(config)
    if config.mode == "image":
        build_image_cache(
            evalset,
            encoder,
            output,
            batch_size=config.batch.size,
            workers=config.batch.workers,
            mode=write_mode,
        )
        return
    if config.mode == "patch":
        source = validate_bound_cache(_source_cache(config))
        build_patch_cache(
            evalset,
            encoder,
            source,
            output,
            batch_size=config.batch.size,
            workers=config.batch.workers,
            mode=write_mode,
        )
        return
    raise ValueError(f"mode: expected image, patch, or subset, got {config.mode!r}")

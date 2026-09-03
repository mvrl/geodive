"""Build image, patch, text, and subset caches."""

from __future__ import annotations

from pathlib import Path

from geodive.adapter.encoders import CheckpointEncoder
from geodive.cache.image import build_image_cache
from geodive.cache.patches import build_patch_cache
from geodive.cache.schema import validate_bound_cache
from geodive.cache.subset import build_cache_subset
from geodive.cache.text import build_text_cache
from geodive.cache_config import CacheConfig
from geodive.data.captions import (
    generate_caption_corpus,
    merge_caption_shards,
    render_caption_examples,
)
from geodive.data.evalset import (
    build_dense20k_evalset,
    build_smoke_evalset,
    load_dense20k_imagery,
)
from geodive.data.text_context import build_text_context
from geodive.io import roots
from geodive.text_config import (
    CaptionDataConfig,
    CaptionExampleConfig,
    CaptionMergeConfig,
    TextCacheConfig,
    TextContextConfig,
    TextSubsetConfig,
)


def _checkpoint_path(config: CacheConfig) -> Path:
    value = config.encoder
    path = Path(value)
    return path if path.is_absolute() else roots().checkpoints / path


def _source_cache(config: CacheConfig) -> Path:
    path = Path(config.source_cache)
    return path if path.is_absolute() else roots().data / path


def _evalset(config: CacheConfig):
    """Build the evalset for one dataset directory below the data root.

    Any name other than ``smoke`` is a directory holding the evaluation layout
    the README documents, so a caller may cache their own tiles. The name is
    recorded in the cache, which is what stops one dataset's cache from being
    resumed against another.
    """
    if config.dataset == "smoke":
        if config.tag_vocab is not None:
            raise ValueError(
                f"tag_vocab: expected null for smoke categories, got {config.tag_vocab!r}"
            )
        return build_smoke_evalset(
            num_queries=config.num_queries, seed=config.seed,
            min_pixel_area=config.min_pixel_area,
            gallery_size=config.gallery_size, tile_px=config.tile_px,
        )
    root = roots().data / config.dataset
    if not root.is_dir():
        raise ValueError(f"dataset: expected a directory below the data root, got {root}")
    imagery = load_dense20k_imagery(root / "imagery")
    return build_dense20k_evalset(
        imagery, root / "instances/inst_metadata.npz",
        tag_vocab=config.tag_vocab, num_queries=config.num_queries,
        seed=config.seed, min_pixel_area=config.min_pixel_area,
        gallery_size=config.gallery_size, tile_px=config.tile_px,
        crop_padding=config.crop.padding, min_pad_px=config.crop.min_pixels,
        name=config.dataset,
    )


def execute(
    config: CacheConfig | TextCacheConfig | TextSubsetConfig | CaptionDataConfig
    | CaptionMergeConfig | TextContextConfig | CaptionExampleConfig,
    mode: str,
) -> None:
    if isinstance(config, CaptionDataConfig):
        generate_caption_corpus(config, mode)
        return
    if isinstance(config, CaptionMergeConfig):
        merge_caption_shards(config, mode)
        return
    if isinstance(config, TextContextConfig):
        build_text_context(config, mode)
        return
    if isinstance(config, CaptionExampleConfig):
        render_caption_examples(config, mode)
        return
    if isinstance(config, TextCacheConfig):
        build_text_cache(config, mode)
        return
    if config.mode == "subset":
        if not isinstance(config, TextSubsetConfig):
            raise ValueError(f"mode: expected n_sites and subset_seed for subset, got {type(config).__name__}")
        build_cache_subset(config, mode)
        return
    output = Path(config.output)
    if config.batch.size <= 0 or config.batch.workers < 0:
        raise ValueError(f"batch: expected positive size and non-negative workers, got {(config.batch.size, config.batch.workers)!r}")
    if config.mode == "patch" and not config.source_cache:
        raise ValueError("source_cache: expected non-empty path for patch, got empty")
    evalset = _evalset(config)
    encoder = CheckpointEncoder(str(_checkpoint_path(config)), device=config.device)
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

"""Build optional synthetic training samples and evaluation forests."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from geodive.tree import child_ids

if TYPE_CHECKING:
    from geodive.data.gallery import EvalSet
    from geodive.data.instances import InstanceDataModule


class _SyntheticInstances(Dataset):
    def __init__(self, count: int, image_size: int, seed: int) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.tiles = torch.randn(count, 3, image_size, image_size, generator=generator)
        self.queries = self.tiles.mul(0.75).add(0.1)

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int) -> dict[str, Any]:
        query = self.queries[index]
        return {
            "image": self.tiles[index],
            "query_image": query,
            "location": f"10_{index // 2}_{index // 2}",
            "instance_id": index,
        }


def build_synthetic_datamodule(batch_size: int, seed: int) -> InstanceDataModule:
    """Build the bounded CPU-only structural training fixture."""
    from geodive.data.instances import InstanceDataModule

    def factory(split: str) -> _SyntheticInstances:
        return _SyntheticInstances(8 if split == "train" else 4, 32, seed + (split == "val"))

    return InstanceDataModule(factory, batch_size, 0)


def build_smoke_evalset(
    *,
    num_queries: int | None,
    seed: int,
    min_pixel_area: int,
    gallery_size: int | None,
    tile_px: int,
    depth: int = 1,
) -> EvalSet:
    """Build a tiny complete forest with synthetic PIL imagery."""
    from geodive.data.gallery import EvalSet, ImageQuery, _gallery_ids, _validate_evalset_options

    if depth < 1:
        raise ValueError(f"depth: expected positive integer, got {depth}")
    _validate_evalset_options(num_queries, min_pixel_area, gallery_size, tile_px)
    rng = np.random.default_rng(seed)
    node_ids = []
    site_of: dict[str, str] = {}
    for site in range(6):
        x = 100 + site
        members = [f"10_{x}_{x}"]
        frontier = members
        for _ in range(depth):
            frontier = [child for tile in frontier for child in child_ids(tile)]
            members.extend(frontier)
        node_ids.extend(members)
        site_of.update({tile: str(site) for tile in members})
    node_ids = sorted(node_ids)
    images = [Image.fromarray(rng.integers(0, 256, (tile_px, tile_px, 3), dtype=np.uint8)) for _ in node_ids]
    tile_to_row = {tile: index for index, tile in enumerate(node_ids)}
    targets = [tile for tile in node_ids if tile.startswith(f"{10 + depth}_")]
    pixel_area = 0.1 * tile_px * tile_px
    eligible = [index for index in range(len(targets)) if pixel_area >= min_pixel_area]
    if num_queries is not None and num_queries < len(eligible):
        eligible = sorted(random.Random(seed).sample(eligible, num_queries))
    low, high = 3 * tile_px / 16, 13 * tile_px / 16
    queries = [
        ImageQuery(
            index,
            targets[index],
            np.array([low, low, high, high], np.float32),
            0.1,
            "other",
        )
        for index in eligible
    ]
    site_members: dict[str, list[str]] = {}
    for tile in node_ids:
        site_members.setdefault(site_of[tile], []).append(tile)
    gallery = _gallery_ids(
        set(query.target_id for query in queries),
        site_of,
        site_members,
        gallery_size,
        seed,
    )
    rows = [tile_to_row[tile] for tile in gallery]
    return EvalSet(
        gallery,
        rows,
        queries,
        images.__getitem__,
        tile_to_row,
        num_queries,
        seed,
        min_pixel_area,
        gallery_size,
        tile_px,
        "disabled",
        site_ids=site_of,
        dataset_builder="smoke",
        dataset_options={"depth": depth},
    )


def build_cache_evalset(config):
    """Build a synthetic evaluation forest from the cache recipe."""
    if config.tag_vocab is not None:
        raise ValueError(f"tag_vocab: expected null for smoke categories, got {config.tag_vocab!r}")
    return build_smoke_evalset(
        num_queries=config.num_queries,
        seed=config.seed,
        min_pixel_area=config.min_pixel_area,
        gallery_size=config.gallery_size,
        tile_px=config.tile_px,
        depth=config.dataset_options.get("depth", 1),
    )


def validate_cache_options(options: Mapping[str, Any]) -> None:
    """Require a positive forest depth and known synthetic dataset options."""
    from geodive.config import ConfigError, validate_positive_integer

    unknown = sorted(set(options) - {"depth"})
    if unknown:
        raise ConfigError(f"dataset_options: expected depth, got {unknown!r}")
    validate_positive_integer("dataset_options.depth", options.get("depth", 1))


TRAIN_DATA_FACTORIES = {"smoke": build_synthetic_datamodule}
CACHE_EVALSET_FACTORIES = {"smoke": build_cache_evalset}
CACHE_DATASET_VALIDATORS = {"smoke": validate_cache_options}

__all__ = ["build_synthetic_datamodule", "build_smoke_evalset"]

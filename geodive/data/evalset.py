"""Build Dense-20K galleries and image-query metadata in deterministic order."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from geodive.data.crops import crop_with_padding
from geodive.data.instances import image_to_rgb

TIER1_KEYS = frozenset({
    "building", "amenity", "shop", "office", "tourism", "leisure", "landuse",
    "natural", "waterway", "railway", "boundary", "place", "power", "sport",
    "military", "healthcare", "public_transport", "aeroway", "man_made",
    "historic", "religion", "barrier",
})


@dataclass(frozen=True)
class ImageQuery:
    """Describe one image crop and its target gallery tile."""

    query_id: int
    target_id: str
    bbox_px: np.ndarray
    size_frac: float
    category: str


@dataclass
class Dense20KEvalSet:
    """Expose one ordered gallery and aligned crop-query sequence."""

    gallery_ids: list[str]
    gallery_rows: list[int]
    queries: list[ImageQuery]
    fetch_image: Callable[[int], Image.Image]
    tile_to_row: dict[str, int]
    crop_padding: float = 0.15
    min_pad_px: int = 4
    crop_fill_value: Sequence[float] = (0.430, 0.411, 0.296)
    name: str = "dense20k"

    @property
    def query_ids(self) -> list[int]:
        return [query.query_id for query in self.queries]

    @property
    def categories(self) -> list[str]:
        return [query.category for query in self.queries]

    @property
    def size_fracs(self) -> np.ndarray:
        return np.asarray([query.size_frac for query in self.queries], dtype=np.float64)

    @property
    def target_ids(self) -> list[str]:
        return [query.target_id for query in self.queries]

    def crop(self, query: ImageQuery) -> Image.Image:
        """Create one query crop from its target tile."""
        image = self.fetch_image(self.tile_to_row[query.target_id])
        crop = crop_with_padding(
            np.asarray(image), query.bbox_px, padding_frac=self.crop_padding,
            min_pad_px=self.min_pad_px, fill_value=self.crop_fill_value,
        )
        if crop is None:
            raise ValueError(f"query.{query.query_id}.bbox_px: expected valid crop, got degenerate")
        return Image.fromarray(crop).convert("RGB")

    def ground_truth(self) -> np.ndarray:
        """Return target indices aligned to query order."""
        index = {node: row for row, node in enumerate(self.gallery_ids)}
        missing = [target for target in self.target_ids if target not in index]
        if missing:
            raise ValueError(f"gallery_ids: expected all query targets, got missing {missing[:5]}")
        return np.asarray([index[target] for target in self.target_ids], dtype=np.int64)


def load_dense20k_imagery(ref: str | Path):
    """Load a local snapshot or a pinned dataset reference."""
    from datasets import load_dataset, load_from_disk

    path = Path(ref)
    value = str(ref)
    local = isinstance(ref, Path) or path.exists() or "/" in value or "\\" in value
    if local:
        if not path.exists():
            raise ValueError(
                f"imagery: expected existing local path, got {value}"
            )
        value = load_from_disk(str(path))
        if hasattr(value, "keys") and "train" in value.keys():
            value = value["train"]
        return value
    return load_dataset(value, split="train")


def _inverse_vocab(path: str | Path | None) -> dict[int, tuple[str, str]]:
    if path is None or not Path(path).is_file():
        return {}
    import torch

    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, Mapping):
        raise ValueError(f"tag_vocab: expected mapping, got {type(value).__name__}")
    return {int(index): tuple(pair) for pair, index in value.items()}


def _category(
    instance: int, tag_ids: np.ndarray | None, tag_ptr: np.ndarray | None,
    vocabulary: Mapping[int, tuple[str, str]],
) -> str:
    if tag_ids is None or tag_ptr is None:
        return "other"
    for tag in tag_ids[int(tag_ptr[instance]) : int(tag_ptr[instance + 1])]:
        pair = vocabulary.get(int(tag))
        if pair is not None and pair[0] in TIER1_KEYS:
            return pair[0]
    return "other"


def _instance_arrays(path: str | Path, categories: bool) -> dict[str, np.ndarray]:
    required = ["pixel_area_at_anchor", "anchor_zoom", "anchor_x", "anchor_y", "bbox_px"]
    optional = ["tag_ids", "tag_ids_ptr"] if categories else []
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(set(required).difference(archive.files))
        if missing:
            raise ValueError(f"instances: expected keys {required}, got missing {missing}")
        if categories:
            absent = sorted({"tag_ids", "tag_ids_ptr"} - set(archive.files))
            if absent:
                raise ValueError(
                    f"instances: expected tag arrays with tag_vocab, got missing {absent}"
                )
        return {key: np.asarray(archive[key]) for key in required + optional if key in archive.files}


def _eligible_instances(
    arrays: Mapping[str, np.ndarray], tile_to_row: Mapping[str, int],
    min_pixel_area: int, num_queries: int | None, seed: int,
) -> list[int]:
    eligible = []
    for index, zoom in enumerate(arrays["anchor_zoom"]):
        if int(arrays["pixel_area_at_anchor"][index]) < min_pixel_area:
            continue
        tile = f"{int(zoom)}_{int(arrays['anchor_x'][index])}_{int(arrays['anchor_y'][index])}"
        if tile in tile_to_row:
            eligible.append(index)
    if num_queries is not None and num_queries < len(eligible):
        eligible = sorted(random.Random(seed).sample(eligible, int(num_queries)))
    return eligible


def _queries(
    arrays: Mapping[str, np.ndarray], ids: Sequence[int],
    tile_to_row: Mapping[str, int], vocabulary: Mapping[int, tuple[str, str]],
) -> list[ImageQuery]:
    output = []
    tag_ids, tag_ptr = arrays.get("tag_ids"), arrays.get("tag_ids_ptr")
    for instance in ids:
        tile = f"{int(arrays['anchor_zoom'][instance])}_{int(arrays['anchor_x'][instance])}_{int(arrays['anchor_y'][instance])}"
        bbox = np.asarray(arrays["bbox_px"][instance], dtype=np.float32)
        if tile not in tile_to_row or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        output.append(ImageQuery(
            int(instance), tile, bbox,
            float(arrays["pixel_area_at_anchor"][instance]) / (256.0 * 256.0),
            _category(instance, tag_ids, tag_ptr, vocabulary),
        ))
    return output


def _gallery_ids(
    required: set[str], site_of: Mapping[str, str], members: Mapping[str, list[str]],
    target_size: int | None, seed: int,
) -> list[str]:
    required_sites = {site_of[tile] for tile in required}
    gallery = {tile for site in required_sites for tile in members[site]}
    if target_size is None:
        gallery.update(tile for rows in members.values() for tile in rows)
    else:
        sites = [site for site in members if site not in required_sites]
        random.Random(seed).shuffle(sites)
        for site in sites:
            if len(gallery) >= target_size:
                break
            gallery.update(members[site])
    return sorted(gallery)


def build_dense20k_evalset(
    imagery: Any, instances: str | Path, *, tag_vocab: str | Path | None = None,
    num_queries: int | None = 5000, seed: int = 42, min_pixel_area: int = 300,
    crop_padding: float = 0.15, min_pad_px: int = 4,
    crop_fill_value: Sequence[float] = (0.430, 0.411, 0.296),
    gallery_size: int | None = None, name: str = "dense20k",
) -> Dense20KEvalSet:
    """Build the paper query sample and complete-site gallery ordering.

    ``name`` identifies the source dataset and is recorded in every cache built
    from this evalset, so a cache cannot be resumed against a different one.
    """
    locations, site_ids = list(imagery["location"]), list(imagery["site_id"])
    normalized = [str(tile) for tile in locations]
    seen: set[str] = set()
    duplicates = sorted(
        {tile for tile in normalized if tile in seen or seen.add(tile)}
    )
    if duplicates:
        raise ValueError(
            f"imagery.location: expected unique tile ids, got duplicates {duplicates[:20]}"
        )
    tile_to_row = {str(tile): index for index, tile in enumerate(locations)}
    members: dict[str, list[str]] = {}
    site_of: dict[str, str] = {}
    for tile, site in zip(locations, site_ids, strict=True):
        members.setdefault(str(site), []).append(str(tile))
        site_of[str(tile)] = str(site)
    vocabulary = _inverse_vocab(tag_vocab)
    arrays = _instance_arrays(instances, bool(vocabulary))
    eligible = _eligible_instances(arrays, tile_to_row, min_pixel_area, num_queries, seed)
    queries = _queries(arrays, eligible, tile_to_row, vocabulary)
    if len(queries) != len(eligible):
        dropped = len(eligible) - len(queries)
        raise ValueError(
            f"instances.bbox_px: expected positive-area boxes, got {dropped} degenerate rows"
        )
    gallery = _gallery_ids(set(query.target_id for query in queries), site_of, members, gallery_size, seed)
    return Dense20KEvalSet(
        gallery, [tile_to_row[tile] for tile in gallery], queries,
        lambda row: image_to_rgb(imagery[int(row)]["image"]), tile_to_row,
        crop_padding, min_pad_px, crop_fill_value, name,
    )


def build_smoke_evalset(seed: int = 0) -> Dense20KEvalSet:
    """Build a tiny complete forest with synthetic PIL imagery."""
    rng = np.random.default_rng(seed)
    node_ids = []
    for site in range(6):
        x = 100 + site
        node_ids.append(f"10_{x}_{x}")
        node_ids.extend(f"11_{2 * x + dx}_{2 * x + dy}" for dx in range(2) for dy in range(2))
    node_ids = sorted(node_ids)
    images = [Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)) for _ in node_ids]
    tile_to_row = {tile: index for index, tile in enumerate(node_ids)}
    targets = [tile for tile in node_ids if tile.startswith("11_")]
    queries = [ImageQuery(i, tile, np.array([6, 6, 26, 26], np.float32), 0.1, "other") for i, tile in enumerate(targets)]
    return Dense20KEvalSet(node_ids, list(range(len(node_ids))), queries, images.__getitem__, tile_to_row)


__all__ = [
    "Dense20KEvalSet", "ImageQuery", "build_dense20k_evalset",
    "build_smoke_evalset", "load_dense20k_imagery",
]

"""Build ordered evaluation galleries and their aligned crop queries for any tiled dataset."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from geodive.data.crops import crop_with_padding, image_to_rgb
from geodive.tree import child_ids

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
class EvalSet:
    """Expose one ordered gallery and aligned crop-query sequence."""

    gallery_ids: list[str]
    gallery_rows: list[int]
    queries: list[ImageQuery]
    fetch_image: Callable[[int], Image.Image]
    tile_to_row: dict[str, int]
    num_queries: int | None
    seed: int
    min_pixel_area: int
    gallery_size: int | None
    tile_px: int
    categories_source: str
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


def load_tiled_imagery(ref: str | Path):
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


def _inverse_vocab(path: Path | None) -> dict[int, tuple[str, str]] | None:
    if path is None:
        return None
    if not path.is_file():
        raise ValueError(f"tag_vocab: expected existing file or explicit null, got {path}")
    import torch

    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, Mapping):
        raise ValueError(f"tag_vocab: expected mapping, got {type(value).__name__}")
    return {int(index): tuple(pair) for pair, index in value.items()}


def _tag_vocab_path(instances: str | Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else Path(instances).parent.parent / path


def _validated_fetch(
    imagery: Any, locations: Sequence[str], tile_px: int,
) -> Callable[[int], Image.Image]:
    def fetch(row: int) -> Image.Image:
        tile = str(locations[int(row)])
        image = image_to_rgb(imagery[int(row)]["image"])
        if image.size != (tile_px, tile_px):
            raise ValueError(
                f"imagery.image[{tile}]: expected {tile_px}x{tile_px} pixels, "
                f"got {image.width}x{image.height}"
            )
        return image

    return fetch


def _validate_evalset_options(
    num_queries: int | None, min_pixel_area: int,
    gallery_size: int | None, tile_px: int,
) -> None:
    if num_queries is not None and num_queries <= 0:
        raise ValueError(f"num_queries: expected positive integer or null, got {num_queries}")
    if min_pixel_area < 0:
        raise ValueError(f"min_pixel_area: expected non-negative integer, got {min_pixel_area}")
    if gallery_size is not None and gallery_size <= 0:
        raise ValueError(f"gallery_size: expected positive integer or null, got {gallery_size}")
    if tile_px <= 0:
        raise ValueError(f"tile_px: expected positive integer, got {tile_px}")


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
    tile_px: int,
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
            float(arrays["pixel_area_at_anchor"][instance]) / float(tile_px * tile_px),
            _category(instance, tag_ids, tag_ptr, vocabulary),
        ))
    return output


def _require_category_hits(
    queries: Sequence[ImageQuery], vocabulary: Mapping[int, tuple[str, str]] | None,
) -> None:
    if vocabulary is not None and queries and all(query.category == "other" for query in queries):
        raise ValueError(
            f"categories: expected at least one Tier-1 tag from tag_vocab, "
            f"got 0 of {len(queries)} queries"
        )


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


def build_evalset(
    imagery: Any, instances: str | Path, *, tag_vocab: str | Path | None,
    num_queries: int | None, seed: int, min_pixel_area: int,
    gallery_size: int | None, tile_px: int,
    crop_padding: float = 0.15, min_pad_px: int = 4,
    crop_fill_value: Sequence[float] = (0.430, 0.411, 0.296),
    name: str = "dense20k",
) -> EvalSet:
    """Build the paper query sample and complete-site gallery ordering.

    ``name`` identifies the source dataset and is recorded in every cache built
    from this evalset, so a cache cannot be resumed against a different one.
    """
    _validate_evalset_options(num_queries, min_pixel_area, gallery_size, tile_px)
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
    vocabulary = _inverse_vocab(_tag_vocab_path(instances, tag_vocab))
    arrays = _instance_arrays(instances, vocabulary is not None)
    eligible = _eligible_instances(arrays, tile_to_row, min_pixel_area, num_queries, seed)
    queries = _queries(arrays, eligible, tile_to_row, vocabulary or {}, tile_px)
    if len(queries) != len(eligible):
        dropped = len(eligible) - len(queries)
        raise ValueError(
            f"instances.bbox_px: expected positive-area boxes, got {dropped} degenerate rows"
        )
    _require_category_hits(queries, vocabulary)
    gallery = _gallery_ids(set(query.target_id for query in queries), site_of, members, gallery_size, seed)
    return EvalSet(
        gallery, [tile_to_row[tile] for tile in gallery], queries,
        _validated_fetch(imagery, normalized, tile_px), tile_to_row,
        num_queries, seed, min_pixel_area, gallery_size, tile_px,
        "disabled" if tag_vocab is None else str(tag_vocab),
        crop_padding, min_pad_px, crop_fill_value, name,
    )


def build_smoke_evalset(
    *, num_queries: int | None, seed: int, min_pixel_area: int,
    gallery_size: int | None, tile_px: int, depth: int = 1,
) -> EvalSet:
    """Build a tiny complete forest with synthetic PIL imagery."""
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
    images = [
        Image.fromarray(rng.integers(0, 256, (tile_px, tile_px, 3), dtype=np.uint8))
        for _ in node_ids
    ]
    tile_to_row = {tile: index for index, tile in enumerate(node_ids)}
    targets = [tile for tile in node_ids if tile.startswith(f"{10 + depth}_")]
    pixel_area = 0.1 * tile_px * tile_px
    eligible = [index for index in range(len(targets)) if pixel_area >= min_pixel_area]
    if num_queries is not None and num_queries < len(eligible):
        eligible = sorted(random.Random(seed).sample(eligible, num_queries))
    low, high = 3 * tile_px / 16, 13 * tile_px / 16
    queries = [ImageQuery(
        index, targets[index], np.array([low, low, high, high], np.float32), 0.1, "other",
    ) for index in eligible]
    site_members: dict[str, list[str]] = {}
    for tile in node_ids:
        site_members.setdefault(site_of[tile], []).append(tile)
    gallery = _gallery_ids(
        set(query.target_id for query in queries), site_of, site_members, gallery_size, seed,
    )
    rows = [tile_to_row[tile] for tile in gallery]
    return EvalSet(
        gallery, rows, queries, images.__getitem__, tile_to_row,
        num_queries, seed, min_pixel_area, gallery_size, tile_px, "disabled",
    )


__all__ = [
    "EvalSet", "ImageQuery", "build_evalset", "build_smoke_evalset",
    "load_tiled_imagery",
]

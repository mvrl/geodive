"""Provide Git-10M crop-to-tile rows and one Lightning data module."""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from geodive.adapter.encoders import get_normalization
from geodive.data.crops import crop_with_padding


@dataclass(frozen=True)
class InstanceOptions:
    """Configure Git-10M instance metadata and split inputs."""

    imagery: str
    metadata: str
    location_index: str
    spatial_split: str
    spatial_split_key: str
    target_mode: str
    min_pixel_area: int
    min_anchor_zoom: int
    max_anchor_zoom: int
    val_ratio: float
    split_seed: int
    max_train_samples: int | None
    max_val_samples: int | None


def image_to_rgb(value: Any) -> Image.Image:
    """Convert a supported imagery value to RGB PIL."""
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, np.ndarray):
        return Image.fromarray(value).convert("RGB")
    raise ValueError(f"image: expected PIL image or ndarray, got {type(value).__name__}")


def resolve_data_path(root: str | Path, value: str, field: str) -> Path:
    """Resolve one dataset-relative path beneath the configured data root."""
    path = Path(value)
    resolved = path if path.is_absolute() else Path(root) / path
    if not resolved.exists():
        raise ValueError(f"{field}: expected existing path, got {resolved}")
    return resolved


def load_git10m_imagery(path: str | Path):
    """Load a local Git-10M Dataset or train split from disk."""
    from datasets import load_from_disk

    source = Path(path)
    if not source.exists():
        raise ValueError(f"instances.imagery: expected local dataset, got {source}")
    value = load_from_disk(str(source))
    if hasattr(value, "keys") and "train" in value.keys():
        value = value["train"]
    return value


def load_location_index(path: str | Path) -> dict[str, int]:
    """Load the unique tile-to-imagery-row index."""
    with Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"location_index: expected mapping, got {type(payload).__name__}")
    if "location_to_indices" in payload:
        if payload.get("format") not in {None, "git10m_location_to_indices_v1"}:
            raise ValueError(f"location_index.format: expected git10m_location_to_indices_v1, got {payload.get('format')!r}")
        payload = payload["location_to_indices"]
    if not isinstance(payload, Mapping):
        raise ValueError(f"location_index: expected tile mapping, got {type(payload).__name__}")
    result: dict[str, int] = {}
    for key, raw in payload.items():
        values = raw if isinstance(raw, list) else [raw]
        if not str(key) or len(values) != 1:
            raise ValueError(f"location_index.{key}: expected one imagery row, got {values!r}")
        result[str(key)] = int(values[0])
    return result


def split_mask(ids: np.ndarray, split: str, val_ratio: float, seed: int) -> np.ndarray:
    """Return the stable instance-id train or validation mask."""
    if split == "all":
        return np.ones(len(ids), dtype=np.bool_)
    if split not in {"train", "val"}:
        raise ValueError(f"split: expected train, val, or all, got {split!r}")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio: expected value in (0, 1), got {val_ratio}")
    buckets = (ids.astype(np.uint64) * np.uint64(11400714819323198485) + np.uint64(seed)) % 10000
    selected = buckets < int(round(val_ratio * 10000))
    return selected if split == "val" else ~selected


def _spatial_mask(count: int, path: Path, key: str) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or key not in payload:
        choices = sorted(payload) if isinstance(payload, Mapping) else []
        raise ValueError(f"instances.spatial_split_key: expected one of {choices}, got {key!r}")
    ids = np.asarray(payload[key], dtype=np.int64)
    if not len(ids) or np.any((ids < 0) | (ids >= count)):
        raise ValueError(f"instances.spatial_split: expected ids in [0, {count}), got invalid")
    mask = np.zeros(count, dtype=np.bool_)
    mask[ids] = True
    return mask


def _read_metadata(path: Path) -> dict[str, np.ndarray]:
    required = ("pixel_area_at_anchor", "anchor_zoom", "anchor_x", "anchor_y", "bbox_px")
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(set(required).difference(archive.files))
        if missing:
            raise ValueError(f"instances.metadata: expected keys {list(required)}, got missing {missing}")
        arrays = {key: np.asarray(archive[key]) for key in required}
    count = len(arrays["anchor_zoom"])
    if any(len(value) != count for value in arrays.values()) or arrays["bbox_px"].shape != (count, 4):
        shapes = {key: value.shape for key, value in arrays.items()}
        raise ValueError(f"instances.metadata: expected aligned rows and bbox [N,4], got {shapes}")
    return arrays


def _active_ids(
    arrays: Mapping[str, np.ndarray], index: Mapping[str, int], split_path: Path,
    options: InstanceOptions, split: str, limit: int | None,
) -> np.ndarray:
    area, zoom = arrays["pixel_area_at_anchor"], arrays["anchor_zoom"]
    mask = (area >= options.min_pixel_area) & (zoom >= options.min_anchor_zoom)
    mask &= zoom <= options.max_anchor_zoom
    if options.target_mode == "parent":
        mask &= zoom > 10
    elif options.target_mode != "anchor":
        raise ValueError(f"instances.target_mode: expected anchor or parent, got {options.target_mode!r}")
    mask &= _spatial_mask(len(zoom), split_path, options.spatial_split_key)
    ids = np.flatnonzero(mask)
    ids = ids[split_mask(ids, split, options.val_ratio, options.split_seed)]
    anchors = _locations(arrays, ids)
    targets = _target_locations(arrays, ids, options.target_mode)
    available = [anchor in index and target in index for anchor, target in zip(anchors, targets, strict=True)]
    ids = ids[np.asarray(available, dtype=np.bool_)]
    if limit is not None and limit > 0 and len(ids) > limit:
        rng = np.random.default_rng(options.split_seed)
        ids = np.sort(rng.choice(ids, size=limit, replace=False))
    if not len(ids):
        raise ValueError(f"instances.{split}: expected at least one active row, got empty")
    return ids.astype(np.int64, copy=False)


def _locations(arrays: Mapping[str, np.ndarray], ids: np.ndarray) -> list[str]:
    zoom, xs, ys = arrays["anchor_zoom"], arrays["anchor_x"], arrays["anchor_y"]
    return [f"{int(zoom[row])}_{int(xs[row])}_{int(ys[row])}" for row in ids]


def _target_locations(
    arrays: Mapping[str, np.ndarray], ids: np.ndarray, target_mode: str,
) -> list[str]:
    if target_mode == "anchor":
        return _locations(arrays, ids)
    zoom, xs, ys = arrays["anchor_zoom"], arrays["anchor_x"], arrays["anchor_y"]
    return [
        f"{int(zoom[row]) - 1}_{int(xs[row]) >> 1}_{int(ys[row]) >> 1}"
        for row in ids
    ]


def _transform(image_size: int, backbone: str, train: bool) -> Callable[[Image.Image], torch.Tensor]:
    mean, std = get_normalization(backbone)
    operations: list[Any] = [transforms.Resize((image_size, image_size))]
    if train:
        operations.append(transforms.RandomHorizontalFlip(0.5))
    operations.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(operations)


class Git10MInstanceDataset(Dataset):
    """Return one query crop and its anchor tile for each active instance."""

    def __init__(
        self, metadata: Path | Mapping[str, np.ndarray], imagery: Any,
        location_index: Path | Mapping[str, int], spatial_split: Path,
        options: InstanceOptions, *, split: str, backbone: str, crop_padding: float,
        crop_min_pixels: int, image_size: int = 224,
    ) -> None:
        self.arrays = _read_metadata(metadata) if isinstance(metadata, Path) else dict(metadata)
        self.index = load_location_index(location_index) if isinstance(location_index, Path) else dict(location_index)
        self.imagery = imagery
        limit = options.max_train_samples if split == "train" else options.max_val_samples
        self.ids = _active_ids(self.arrays, self.index, spatial_split, options, split, limit)
        self.anchor_locations = _locations(self.arrays, self.ids)
        self.locations = _target_locations(self.arrays, self.ids, options.target_mode)
        self.transform = _transform(image_size, backbone, split == "train")
        self.padding = float(crop_padding)
        self.min_pixels = int(crop_min_pixels)
        self.fill = get_normalization(backbone)[0]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        instance_id = int(self.ids[index])
        location = self.locations[index]
        anchor = image_to_rgb(self.imagery[self.index[self.anchor_locations[index]]]["image"])
        tile = image_to_rgb(self.imagery[self.index[location]]["image"])
        crop = crop_with_padding(
            np.asarray(anchor), self.arrays["bbox_px"][instance_id],
            padding_frac=self.padding, min_pad_px=self.min_pixels, fill_value=self.fill,
        )
        if crop is None:
            raise ValueError(f"bbox_px: expected non-degenerate crop, got row {instance_id}")
        query = self.transform(Image.fromarray(crop).convert("RGB"))
        return {
            "image": self.transform(tile),
            "query_image": query,
            "location": location,
            "instance_id": instance_id,
            "bound_descendant_images": query.unsqueeze(0),
            "subtree_size": 1.0,
        }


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
            "image": self.tiles[index], "query_image": query,
            "location": f"10_{index // 2}_{index // 2}", "instance_id": index,
            "bound_descendant_images": query.unsqueeze(0), "subtree_size": 1.0,
        }


def instance_collate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate fixed tiles and variable descendant sets."""
    descendants = [row["bound_descendant_images"] for row in rows]
    owner = [torch.full((len(value),), index, dtype=torch.long) for index, value in enumerate(descendants)]
    return {
        "image": torch.stack([row["image"] for row in rows]),
        "query_image": torch.stack([row["query_image"] for row in rows]),
        "location": [row["location"] for row in rows],
        "instance_id": torch.tensor([row["instance_id"] for row in rows]),
        "bound_descendant_images": torch.cat(descendants),
        "bound_descendant_owner": torch.cat(owner),
        "subtree_size": torch.tensor([row["subtree_size"] for row in rows]),
    }


class InstanceDataModule(pl.LightningDataModule):
    """Build train and validation loaders from one split-aware factory."""

    def __init__(self, factory: Callable[[str], Dataset], batch_size: int, workers: int) -> None:
        super().__init__()
        self.factory, self.batch_size, self.workers = factory, int(batch_size), int(workers)

    def setup(self, stage: str | None = None) -> None:
        if stage in {None, "fit"}:
            self.train_dataset, self.val_dataset = self.factory("train"), self.factory("val")

    def _loader(self, dataset: Dataset, shuffle: bool, drop_last: bool) -> DataLoader:
        kwargs: dict[str, Any] = {
            "batch_size": self.batch_size, "shuffle": shuffle, "drop_last": drop_last,
            "num_workers": self.workers, "collate_fn": instance_collate,
            "persistent_workers": self.workers > 0, "pin_memory": torch.cuda.is_available(),
        }
        if self.workers:
            kwargs["prefetch_factor"] = 4
        return DataLoader(dataset, **kwargs)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, True, True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset, False, False)


def build_instance_datamodule(
    options: InstanceOptions, data_root: str | Path, *, backbone: str,
    crop_padding: float, crop_min_pixels: int, batch_size: int, workers: int,
) -> InstanceDataModule:
    """Build the local Git-10M training data module."""
    imagery_path = resolve_data_path(data_root, options.imagery, "instances.imagery")
    metadata = resolve_data_path(data_root, options.metadata, "instances.metadata")
    location = resolve_data_path(data_root, options.location_index, "instances.location_index")
    spatial = resolve_data_path(data_root, options.spatial_split, "instances.spatial_split")
    imagery = load_git10m_imagery(imagery_path)
    arrays = _read_metadata(metadata)
    tile_index = load_location_index(location)
    factory = lambda split: Git10MInstanceDataset(
        arrays, imagery, tile_index, spatial, options, split=split, backbone=backbone,
        crop_padding=crop_padding, crop_min_pixels=crop_min_pixels,
    )
    return InstanceDataModule(factory, batch_size, workers)


def build_synthetic_datamodule(batch_size: int, seed: int) -> InstanceDataModule:
    """Build the bounded CPU-only structural training fixture."""
    factory = lambda split: _SyntheticInstances(8 if split == "train" else 4, 32, seed + (split == "val"))
    return InstanceDataModule(factory, batch_size, 0)


__all__ = [
    "Git10MInstanceDataset", "InstanceDataModule", "InstanceOptions",
    "build_instance_datamodule",
    "build_synthetic_datamodule", "image_to_rgb", "instance_collate",
    "load_git10m_imagery", "load_location_index", "split_mask",
]

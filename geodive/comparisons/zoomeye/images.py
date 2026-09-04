"""Encode query and tile imagery for caption-first ZoomEye prompts."""

from __future__ import annotations

import base64
import hashlib
import io
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from geodive.data.crops import crop_query
from geodive.tree import PyramidTree, parse_tile_id

PATCH_SCALE = 1.2


@dataclass(frozen=True)
class EncodedImage:
    """Hold canonical pixels, PNG transport bytes, and a semantic digest."""

    image: Image.Image = field(compare=False, repr=False)
    png: bytes = field(compare=False, repr=False)
    sha256: str
    width: int
    height: int

    @property
    def data_url(self) -> str:
        """Return an inline PNG URL."""
        return "data:image/png;base64," + base64.b64encode(self.png).decode("ascii")


def encode_image(image: Image.Image) -> EncodedImage:
    """Encode RGB pixels and hash dimensions plus uncompressed content."""
    rgb = image.convert("RGB")
    prefix = f"RGB|{rgb.width}|{rgb.height}|".encode("ascii")
    digest = hashlib.sha256(prefix + rgb.tobytes()).hexdigest()
    buffer = io.BytesIO()
    rgb.save(buffer, format="PNG", optimize=False)
    return EncodedImage(rgb, buffer.getvalue(), digest, rgb.width, rgb.height)


def root_of(tree: PyramidTree, tile: str) -> str:
    """Return the natural root containing a present tile."""
    if tile not in tree.index_of:
        raise ValueError(f"tile: expected present tree node, got {tile!r}")
    current = tile
    while tree.parent(current) is not None:
        current = str(tree.parent(current))
    return current


def focus_rectangle(tree: PyramidTree, node: str, patch_scale: float = PATCH_SCALE) -> tuple[int, int, int, int]:
    """Return a node footprint in its root image frame."""
    root = root_of(tree, node)
    depth = tree.depth(node)
    if depth == 0:
        return 0, 0, 255, 255
    root_position, node_position = parse_tile_id(root), parse_tile_id(node)
    if root_position is None or node_position is None or node_position[0] - root_position[0] != depth:
        raise ValueError(f"node: expected immediate quadtree path from {root}, got {node}")
    scale = 2**depth
    local_x = node_position[1] - root_position[1] * scale
    local_y = node_position[2] - root_position[2] * scale
    x0, x1 = 256.0 * local_x / scale, 256.0 * (local_x + 1) / scale
    y0, y1 = 256.0 * local_y / scale, 256.0 * (local_y + 1) / scale
    width, height = (x1 - x0) * patch_scale, (y1 - y0) * patch_scale
    center_x, center_y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    values = (
        max(0.0, center_x - width / 2),
        max(0.0, center_y - height / 2),
        min(255.0, center_x + width / 2),
        min(255.0, center_y + height / 2),
    )
    return tuple(int(round(value)) for value in values)


def _parts(images: Sequence[EncodedImage], texts: Sequence[str]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for image, text in zip(images, texts):
        parts.append({"type": "image_url", "image_url": {"url": image.data_url}})
        if text:
            parts.append({"type": "text", "text": text})
    return parts


def prompt_messages(images: Sequence[EncodedImage], text: str, *, zoom: bool = False) -> list[dict[str, Any]]:
    """Build native one-image or two-image chat content."""
    if zoom:
        if len(images) != 2:
            raise ValueError(f"images: expected two zoom images, got {len(images)}")
        texts = (
            "\nThis is the main image, and the section enclosed by the red rectangle is the focus region.\n",
            "\nThis is the zoomed-in view of the focus region.\n" + text,
        )
    else:
        if len(images) != 1:
            raise ValueError(f"images: expected one global image, got {len(images)}")
        texts = (text,)
    return [{"role": "user", "content": _parts(images, texts)}]


class ImageRepository:
    """Load native 256-pixel imagery with a bounded decoded-image cache."""

    def __init__(self, path: str, *, cache_size: int = 1024):
        from datasets import load_from_disk

        dataset = load_from_disk(path)
        if hasattr(dataset, "keys") and "train" in dataset.keys():
            dataset = dataset["train"]
        self.dataset = dataset
        self.path = path
        self.cache_size = cache_size
        locations = [str(tile) for tile in dataset["location"]]
        if len(locations) != len(set(locations)):
            raise ValueError(
                f"imagery.location: expected unique values, got {len(locations)} rows "
                f"and {len(set(locations))} distinct locations"
            )
        self.location_to_row = {tile: index for index, tile in enumerate(locations)}
        self._cache: OrderedDict[str, EncodedImage] = OrderedDict()
        self._context: OrderedDict[str, EncodedImage] = OrderedDict()

    def tile(self, tile_id: str) -> EncodedImage:
        """Load and encode one native gallery tile."""
        cached = self._cache.pop(tile_id, None)
        if cached is not None:
            self._cache[tile_id] = cached
            return cached
        if tile_id not in self.location_to_row:
            raise ValueError(f"tile: expected imagery location, got {tile_id!r}")
        image = self.dataset[self.location_to_row[tile_id]]["image"].convert("RGB")
        image.load()
        if image.size != (256, 256):
            raise ValueError(f"tile.size: expected (256, 256), got {image.size}")
        encoded = encode_image(image)
        self._cache[tile_id] = encoded
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return encoded

    def query_crop(self, row: Mapping[str, Any]) -> EncodedImage:
        """Rebuild a query crop and enforce its semantic pixel digest."""
        source = np.asarray(self.tile(str(row["target_tile"])).image)
        crop = crop_query(source, row["bbox"], preset="image", tile_size=256)
        if crop is None:
            raise ValueError(f"query_crop: expected positive-area crop, got inst_id {row['inst_id']}")
        encoded = encode_image(Image.fromarray(crop).convert("RGB"))
        expected = row.get("query_image_sha256")
        if expected is not None and encoded.sha256 != str(expected):
            raise ValueError(f"query_image_sha256: expected {expected}, got {encoded.sha256}")
        return encoded

    def root_context(self, tree: PyramidTree, node: str) -> EncodedImage:
        """Draw the node footprint on its native root tile."""
        cached = self._context.pop(node, None)
        if cached is not None:
            self._context[node] = cached
            return cached
        image = self.tile(root_of(tree, node)).image.copy()
        ImageDraw.Draw(image).rectangle(focus_rectangle(tree, node), outline="red", width=2)
        encoded = encode_image(image)
        self._context[node] = encoded
        while len(self._context) > self.cache_size:
            self._context.popitem(last=False)
        return encoded


__all__ = [
    "EncodedImage",
    "ImageRepository",
    "encode_image",
    "focus_rectangle",
    "prompt_messages",
    "root_of",
]

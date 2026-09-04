"""Create square query crops with normalization-mean boundary fill."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from PIL import Image

from geodive.adapter.encoders import SATELLITE_MEAN


@dataclass(frozen=True)
class CropPreset:
    """Define padding for one canonical query-crop use."""

    padding: float
    min_pixels: int


IMAGE_QUERY_CROP = CropPreset(padding=0.15, min_pixels=4)
CROP_PRESETS = {"image": IMAGE_QUERY_CROP}


def _fill_value(image: np.ndarray, value: Sequence[float] | np.ndarray | float) -> np.ndarray | int:
    converted = np.asarray(value, dtype=np.float64)
    if converted.ndim > 1:
        raise ValueError(f"fill_value: expected scalar or channel vector, got shape {converted.shape}")
    if image.ndim > 2 and converted.size not in {1, image.shape[-1]}:
        raise ValueError(f"fill_value: expected 1 or {image.shape[-1]} channels, got {converted.size}")
    if np.issubdtype(image.dtype, np.integer):
        maximum = float(np.iinfo(image.dtype).max)
        if converted.size and float(np.nanmax(np.abs(converted))) <= 1.0:
            converted = converted * maximum
        converted = np.rint(np.clip(converted, 0, maximum)).astype(image.dtype, copy=False)
    else:
        converted = converted.astype(image.dtype, copy=False)
    return converted.reshape(-1)[0].item() if converted.size == 1 else converted


def _crop_window(
    image: np.ndarray,
    window: tuple[float, float, float, float],
    fill_value: Sequence[float] | np.ndarray | float,
) -> np.ndarray | None:
    xmin, ymin, xmax, ymax = window
    xmin_i, ymin_i = int(np.floor(xmin)), int(np.floor(ymin))
    xmax_i, ymax_i = int(np.ceil(xmax)), int(np.ceil(ymax))
    if xmax_i <= xmin_i or ymax_i <= ymin_i:
        return None
    height, width = image.shape[:2]
    ixmin, iymin = max(0, xmin_i), max(0, ymin_i)
    ixmax, iymax = min(width, xmax_i), min(height, ymax_i)
    if ixmax <= ixmin or iymax <= iymin:
        return None
    crop = image[iymin:iymax, ixmin:ixmax]
    pads = (iymin - ymin_i, ymax_i - iymax, ixmin - xmin_i, xmax_i - ixmax)
    if not any(pads):
        return crop
    output_shape = (ymax_i - ymin_i, xmax_i - xmin_i) + image.shape[2:]
    output = np.empty(output_shape, dtype=image.dtype)
    output[...] = _fill_value(image, fill_value)
    top, _, left, _ = pads
    output[top : top + crop.shape[0], left : left + crop.shape[1], ...] = crop
    return output


def _square_window(
    image_shape: tuple[int, ...],
    bbox: np.ndarray,
    padding_frac: float,
    min_pad_px: int,
    tile_size: int,
) -> tuple[float, float, float, float]:
    height, width = image_shape[:2]
    scale_x, scale_y = width / tile_size, height / tile_size
    xmin, ymin, xmax, ymax = map(float, bbox)
    xmin, xmax = xmin * scale_x, xmax * scale_x
    ymin, ymax = ymin * scale_y, ymax * scale_y
    long_side = max(xmax - xmin, ymax - ymin)
    padding = max(float(min_pad_px), padding_frac * long_side)
    padded = (xmin - padding, ymin - padding, xmax + padding, ymax + padding)
    side = max(padded[2] - padded[0], padded[3] - padded[1])
    center_x, center_y = 0.5 * (padded[0] + padded[2]), 0.5 * (padded[1] + padded[3])
    square = [center_x - side / 2, center_y - side / 2, center_x + side / 2, center_y + side / 2]
    if side <= width and square[0] < 0:
        square[0], square[2] = 0.0, side
    elif side <= width and square[2] > width:
        square[0], square[2] = width - side, float(width)
    if side <= height and square[1] < 0:
        square[1], square[3] = 0.0, side
    elif side <= height and square[3] > height:
        square[1], square[3] = height - side, float(height)
    return tuple(square)


def crop_with_padding(
    image: np.ndarray,
    bbox_px: Sequence[float] | np.ndarray,
    *,
    padding_frac: float,
    min_pad_px: int,
    tile_size: int = 256,
    fill_value: Sequence[float] | np.ndarray | float = SATELLITE_MEAN,
) -> np.ndarray | None:
    """Return one square-expanded crop under explicit padding settings."""
    image = np.asarray(image)
    bbox = np.asarray(bbox_px, dtype=np.float64)
    if image.ndim not in {2, 3} or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"image: expected non-empty HxW or HxWxC array, got shape {image.shape}")
    if bbox.shape != (4,) or not np.isfinite(bbox).all():
        raise ValueError(f"bbox_px: expected four finite values, got {bbox_px!r}")
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        raise ValueError(f"bbox_px: expected positive-area box, got {bbox.tolist()}")
    if padding_frac < 0 or min_pad_px < 0 or tile_size <= 0:
        raise ValueError(
            f"crop settings: expected non-negative padding and positive tile_size, "
            f"got {(padding_frac, min_pad_px, tile_size)!r}"
        )
    window = _square_window(image.shape, bbox, padding_frac, min_pad_px, tile_size)
    return _crop_window(image, window, fill_value)


def crop_query(
    image: np.ndarray,
    bbox_px: Sequence[float] | np.ndarray,
    *,
    preset: str = "image",
    tile_size: int = 256,
    normalization_mean: Sequence[float] = SATELLITE_MEAN,
) -> np.ndarray | None:
    """Apply the image-query crop preset."""
    if preset not in CROP_PRESETS:
        raise ValueError(f"preset: expected image, got {preset!r}")
    settings = CROP_PRESETS[preset]
    return crop_with_padding(
        image,
        bbox_px,
        padding_frac=settings.padding,
        min_pad_px=settings.min_pixels,
        tile_size=tile_size,
        fill_value=normalization_mean,
    )


def image_to_rgb(value: Any) -> Image.Image:
    """Convert a supported imagery value to RGB PIL."""
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, np.ndarray):
        return Image.fromarray(value).convert("RGB")
    raise ValueError(f"image: expected PIL image or ndarray, got {type(value).__name__}")


__all__ = [
    "CROP_PRESETS",
    "CropPreset",
    "IMAGE_QUERY_CROP",
    "crop_query",
    "crop_with_padding",
    "image_to_rgb",
]

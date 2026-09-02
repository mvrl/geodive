"""Test canonical crop geometry, presets, and boundary fill."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from geodive.adapter.encoders import SATELLITE_MEAN, SATELLITE_STD
from geodive.data.crops import CAPTION_CROP, IMAGE_QUERY_CROP, crop_query, crop_with_padding

FIXTURE = Path(__file__).parents[1] / "fixtures/crop_goldens.json"


def _image(dtype=np.uint8) -> np.ndarray:
    image = np.zeros((10, 10, 3), dtype=dtype)
    yy, xx = np.indices((10, 10))
    image[..., 0] = xx
    image[..., 1] = yy
    image[..., 2] = 100
    return image


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes()).hexdigest()


def test_square_expand_adds_real_context_to_make_square() -> None:
    image = _image()
    crop = crop_with_padding(
        image,
        [2, 2, 8, 4],
        padding_frac=0.0,
        min_pad_px=0,
        tile_size=10,
    )
    assert crop is not None
    np.testing.assert_array_equal(crop, image[0:6, 2:8])


def test_both_presets_match_frozen_reference() -> None:
    expected = json.loads(FIXTURE.read_text())
    for preset in ("image", "caption"):
        crop = crop_query(_image(), [2, 2, 8, 4], preset=preset, tile_size=10)
        assert crop is not None
        assert list(crop.shape) == expected[preset]["shape"]
        assert _digest(crop) == expected[preset]["sha256"]
    assert IMAGE_QUERY_CROP.padding == 0.15 and IMAGE_QUERY_CROP.min_pixels == 4
    assert CAPTION_CROP.padding == 0.30 and CAPTION_CROP.min_pixels == 16


def test_boundary_case_matches_frozen_geometry() -> None:
    expected = json.loads(FIXTURE.read_text())["boundary"]
    crop = crop_query(_image(), [0, 0, 4, 2], preset="image", tile_size=10)
    assert crop is not None
    assert list(crop.shape) == expected["shape"]
    assert _digest(crop) == expected["sha256"]


def test_off_tile_fill_is_the_normalization_mean() -> None:
    crop = crop_query(_image(), [2, 2, 8, 4], preset="caption", tile_size=10)
    assert crop is not None
    np.testing.assert_array_equal(crop[0, 0], np.array([110, 105, 75], dtype=np.uint8))
    floating = np.zeros((10, 10, 3), dtype=np.float32)
    filled = crop_query(floating, [2, 2, 8, 4], preset="caption", tile_size=10)
    assert filled is not None
    mean = np.asarray(SATELLITE_MEAN, dtype=np.float32)
    std = np.asarray(SATELLITE_STD, dtype=np.float32)
    np.testing.assert_array_equal(filled[0, 0], mean)
    normalized = (filled[0, 0] - mean) / std
    np.testing.assert_allclose(normalized, 0.0, rtol=0.0, atol=0.0)

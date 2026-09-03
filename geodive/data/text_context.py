"""Build settlement and land-cover context for caption tiles."""

from __future__ import annotations

import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from geodive.io import ArtifactInfo, atomic_write
from geodive.text_config import TextContextConfig

WC_CODES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)
_WORLD_COVER_INDEX: list[tuple[float, float, float, float, str]] | None = None


def tile_bounds(zoom: int, x: int, y: int) -> tuple[float, float, float, float]:
    """Return west, south, east, and north Web Mercator tile bounds."""
    scale = 2.0**zoom
    latitude = lambda tile_y: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * tile_y / scale))))
    return x / scale * 360 - 180, latitude(y + 1), (x + 1) / scale * 360 - 180, latitude(y)


def tile_centroid(zoom: int, x: int, y: int) -> tuple[float, float]:
    """Return the longitude and latitude of a Web Mercator tile center."""
    scale = 2.0**zoom
    longitude = (x + 0.5) / scale * 360 - 180
    latitude = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 0.5) / scale))))
    return longitude, latitude


def _world_cover_index(root: str) -> list[tuple[float, float, float, float, str]]:
    global _WORLD_COVER_INDEX
    if _WORLD_COVER_INDEX is None:
        import rasterio

        result = []
        for path in sorted(Path(root).glob("*.tif")):
            with rasterio.open(path) as raster:
                bounds = raster.bounds
                result.append((bounds.left, bounds.bottom, bounds.right, bounds.top, str(path)))
        _WORLD_COVER_INDEX = result
    return _WORLD_COVER_INDEX


def _world_cover_histogram(payload: tuple[str, str, int]) -> tuple[np.ndarray, float, int]:
    import rasterio
    from rasterio.windows import from_bounds

    tile_id, root, max_cells = payload
    zoom, x, y = (int(value) for value in tile_id.split("_"))
    west, south, east, north = tile_bounds(zoom, x, y)
    hits = [path for left, bottom, right, top, path in _world_cover_index(root)
            if not (east < left or west > right or north < bottom or south > top)]
    counts: Counter[int] = Counter()
    for path in hits:
        with rasterio.open(path) as raster:
            bounds = raster.bounds
            clipped = max(west, bounds.left), max(south, bounds.bottom), min(east, bounds.right), min(north, bounds.top)
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                continue
            window = from_bounds(*clipped, raster.transform)
            height = max(1, min(max_cells, round(window.height)))
            width = max(1, min(max_cells, round(window.width)))
            values, frequencies = np.unique(raster.read(1, window=window, out_shape=(height, width)), return_counts=True)
            counts.update(dict(zip(values.tolist(), frequencies.tolist(), strict=True)))
    valid, total = sum(counts[code] for code in WC_CODES), sum(counts.values())
    if valid == 0:
        return np.zeros(len(WC_CODES), dtype=np.float32), 0.0, len(hits)
    histogram = np.asarray([counts[code] / valid for code in WC_CODES], dtype=np.float32)
    return histogram, float(valid / max(total, 1)), len(hits)


def _load_tile_ids(path: str) -> list[str]:
    source = Path(path)
    if source.suffix == ".parquet":
        frame = pd.read_parquet(source)
        column = "anchor_tile_id" if "anchor_tile_id" in frame else "tile_id"
        return sorted(str(value) for value in frame[column].unique())
    return sorted({value for value in source.read_text(encoding="utf-8").split() if value})


def _settlement_classes(tile_ids: list[str], raster_path: str) -> np.ndarray:
    import pyproj
    import rasterio
    from rasterio.transform import rowcol

    output = np.zeros(len(tile_ids), dtype=np.int16)
    with rasterio.open(raster_path) as raster:
        transform = pyproj.Transformer.from_crs("EPSG:4326", raster.crs, always_xy=True)
        band = raster.read(1)
        for index, tile_id in enumerate(tile_ids):
            zoom, x, y = (int(value) for value in tile_id.split("_"))
            projected = transform.transform(*tile_centroid(zoom, x, y))
            row, column = rowcol(raster.transform, *projected)
            if 0 <= row < band.shape[0] and 0 <= column < band.shape[1]:
                output[index] = band[row, column]
    return output


def _landcover_arrays(config: TextContextConfig, tile_ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    histograms = np.zeros((len(tile_ids), len(WC_CODES)), dtype=np.float32)
    valid_fraction = np.zeros(len(tile_ids), dtype=np.float32)
    file_counts = np.zeros(len(tile_ids), dtype=np.int8)
    if config.skip_landcover:
        return histograms, valid_fraction, file_counts
    _world_cover_index(config.landcover_root)
    payloads = [(tile_id, config.landcover_root, config.max_cells) for tile_id in tile_ids]
    with ProcessPoolExecutor(max_workers=config.run.workers) as pool:
        for index, (histogram, fraction, count) in enumerate(pool.map(_world_cover_histogram, payloads, chunksize=64)):
            histograms[index], valid_fraction[index], file_counts[index] = histogram, fraction, min(count, 127)
    return histograms, valid_fraction, file_counts


def build_text_context(config: TextContextConfig, mode: str) -> ArtifactInfo:
    """Build caption context arrays for the configured tile set."""
    tile_ids = _load_tile_ids(config.tile_ids)
    if not tile_ids:
        raise ValueError(f"tile_ids: expected at least one tile, got {config.tile_ids}")
    settlement = _settlement_classes(tile_ids, config.settlement_raster)
    histograms, valid_fraction, file_counts = _landcover_arrays(config, tile_ids)
    arrays = {
        "node_ids": np.asarray(tile_ids), "smod_class": settlement, "wc_hist": histograms,
        "wc_classes": np.asarray(WC_CODES, dtype=np.int64), "wc_valid_frac": valid_fraction,
        "wc_ncells": file_counts,
    }
    return atomic_write(config.output, arrays, kind="npz", mode=mode)


__all__ = ["build_text_context", "tile_bounds", "tile_centroid"]

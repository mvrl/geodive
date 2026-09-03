"""Rasterize PDFs and compare their coarse visual structure."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def rasterize_pdf(path: str | Path, *, dpi: int = 120) -> Image.Image:
    """Render the first PDF page to an RGB image with Poppler."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"pdf: expected file, got {source}")
    with tempfile.TemporaryDirectory(prefix="geodive-pdf-") as directory:
        prefix = Path(directory) / "page"
        command = ["pdftoppm", "-f", "1", "-singlefile", "-r", str(dpi), "-png", str(source), str(prefix)]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"pdf: expected rasterizable first page, got {source}") from exc
        with Image.open(prefix.with_suffix(".png")) as image:
            return image.convert("RGB")


def _normalized_edges(image: Image.Image, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    grayscale = image.convert("L")
    grayscale.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", size, 255)
    canvas.paste(grayscale, ((size[0] - grayscale.width) // 2, (size[1] - grayscale.height) // 2))
    edges = np.asarray(canvas.filter(ImageFilter.FIND_EDGES), dtype=np.float64) / 255.0
    return np.clip(edges, 0.0, 1.0)


def structural_score(actual: Image.Image, reference: Image.Image) -> float:
    """Return a tolerant score from edge occupancy and projection profiles."""
    left, right = _normalized_edges(actual), _normalized_edges(reference)
    left_mask, right_mask = left > 0.12, right > 0.12
    union = int(np.logical_or(left_mask, right_mask).sum())
    if union == 0:
        raise ValueError("figure edges: expected a non-empty edge union, got 0 pixels")
    overlap = np.logical_and(left_mask, right_mask).sum() / union
    projections = []
    for axis in (0, 1):
        a = left.mean(axis=axis)
        b = right.mean(axis=axis)
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denominator == 0.0:
            raise ValueError(
                f"figure projection[{axis}]: expected non-zero edge norms, got 0.0"
            )
        projections.append(float(np.dot(a, b) / denominator))
    return float(np.clip(0.45 * overlap + 0.275 * sum(projections), 0.0, 1.0))


def compare_pdfs(actual: str | Path, reference: str | Path, *, dpi: int = 120) -> float:
    """Rasterize two first pages and return their structural score."""
    return structural_score(rasterize_pdf(actual, dpi=dpi), rasterize_pdf(reference, dpi=dpi))


__all__ = ["compare_pdfs", "rasterize_pdf", "structural_score"]

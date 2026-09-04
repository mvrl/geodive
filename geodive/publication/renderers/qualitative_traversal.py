"""Compose the frozen five-example qualitative traversal figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

from geodive.io import sha256_file
from geodive.publication.renderers.style import INK, MUTED, ORANGE, apply_style, save_figure


def _validate_hashes(case_pack: Path, case: dict) -> None:
    query = int(case["query"])
    case_dir = case_pack / f"q{query}"
    names = {"query", "root", "target", "panel"}
    names.update(f"path_{index:02d}" for index in range(len(case["chain"])))
    hashes = case["hashes"]
    if not isinstance(hashes, dict) or set(hashes) != names:
        actual = sorted(hashes) if isinstance(hashes, dict) else type(hashes).__name__
        raise ValueError(f"case {query}.hashes: expected {sorted(names)}, got {actual}")
    for name in sorted(names):
        path = case_dir / f"{name}.png"
        if not path.is_file():
            raise ValueError(f"case {query}.{name}: expected hashed image, got missing")
        actual = sha256_file(path)
        if actual != hashes[name]:
            raise ValueError(f"case {query}.{name}: expected sha256 {hashes[name]}, got {actual}")


def load_values(case_pack: Path) -> dict:
    """Load and validate the five exported submitted-case records."""
    path = case_pack / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        cases = manifest["cases"]
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"case pack: expected readable manifest, got {path}") from exc
    if len(cases) != 5:
        raise ValueError(f"case pack: expected five cases, got {len(cases)}")
    required = {"query", "label", "budget", "root", "target", "bbox", "chain", "hashes"}
    for case in cases:
        missing = sorted(required.difference(case))
        if missing:
            raise ValueError(f"case {case.get('query')}: expected complete record, got missing {missing}")
        _validate_hashes(case_pack, case)
    return {"query_ids": [int(case["query"]) for case in cases], "cases": cases}


def _image(path: Path):
    with Image.open(path) as image:
        return image.convert("RGB")


def _show(axis: plt.Axes, image, *, border: bool = False) -> None:
    axis.imshow(image)
    axis.axis("off")
    if border:
        axis.add_patch(Rectangle((0, 0), image.width - 1, image.height - 1,
                                 fill=False, edgecolor=ORANGE, linewidth=1.2))


def _left_case(figure: plt.Figure, cell, case_pack: Path, case: dict) -> None:
    count = len(case["chain"])
    grid = cell.subgridspec(2, count, height_ratios=(1.0, 0.72), hspace=0.12, wspace=0.08)
    case_dir = case_pack / f"q{case['query']}"
    for index in range(count):
        axis = figure.add_subplot(grid[0, index])
        path = case_dir / f"path_{index:02d}.png"
        tile = _image(path)
        if index > 0:
            tile = tile.point(lambda value: int(value * (0.48 + 0.52 * index / (count - 1))))
        _show(axis, tile, border=index == count - 1)
        if index == 0:
            axis.set_title("Root Tile", fontsize=7, color=INK, pad=2)
    query_axis = figure.add_subplot(grid[1, 0])
    _show(query_axis, _image(case_dir / "query.png"), border=True)
    query_axis.set_title(f"Query\n{case['label']}", fontsize=6.5, color=INK, pad=2)
    for index in range(1, count):
        axis = figure.add_subplot(grid[1, index])
        _show(axis, _image(case_dir / f"path_{index:02d}.png"), border=index == count - 1)


def _right_case(figure: plt.Figure, cell, case_pack: Path, case: dict) -> None:
    grid = cell.subgridspec(1, 3, width_ratios=(1, 1, 0.55), wspace=0.12)
    case_dir = case_pack / f"q{case['query']}"
    paths = (case_dir / "root.png", case_dir / "target.png", case_dir / "query.png")
    for index, path in enumerate(paths):
        axis = figure.add_subplot(grid[0, index])
        _show(axis, _image(path), border=index > 0)
        if index == 2:
            axis.set_title(f"Query\n{case['label']}", fontsize=6.2, color=INK, pad=2)


def render(case_pack: Path, output: Path) -> dict:
    """Render the frozen five-case compositor and return case custody values."""
    apply_style()
    values = load_values(case_pack)
    figure = plt.figure(figsize=(7.4, 3.55), dpi=220, facecolor="white")
    outer = figure.add_gridspec(1, 2, width_ratios=(1.45, 1.0), wspace=0.12)
    left = outer[0].subgridspec(2, 1, hspace=0.16)
    right = outer[1].subgridspec(3, 1, hspace=0.16)
    for index, case in enumerate(values["cases"][:2]):
        _left_case(figure, left[index, 0], case_pack, case)
    for index, case in enumerate(values["cases"][2:]):
        _right_case(figure, right[index, 0], case_pack, case)
    figure.text(0.59, 0.5, "", color=MUTED)
    figure.subplots_adjust(left=0.01, right=0.97, top=0.98, bottom=0.02)
    save_figure(figure, output)
    plt.close(figure)
    return values


__all__ = ["load_values", "render"]

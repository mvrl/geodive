"""Render three budgeted quadtree traversals with canonical query crops."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from geodive.publication.renderers.style import BLUE, INK, ORANGE, apply_style, save_figure
from geodive.data.crops import crop_query
from geodive.io import divergent_duplicate, resolve_tile, sha256_file
from geodive.tree import child_ids, parent_id, parse_tile_id

EDGE = "#C9CFD4"
DARK = 0.30
DIM = 0.50
CAPS = {5: 1030, 10: 2060, 25: 5152}
DEFAULT_CASES = ((2702, 5, 0), (1785, 10, 0), (3798, 10, 0))


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"input: expected readable JSON, got {path}") from exc


def load_specs(path: Path) -> tuple[tuple[int, int, int], ...]:
    """Load the ordered traversal cases from a compact manifest."""
    try:
        cases = _json(path)["cases"]
        return tuple((int(case["query"]), int(case["budget"]), int(case["seed"])) for case in cases)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"case manifest: expected query, budget, and seed, got {path}") from exc


def _coords(tile: str) -> tuple[int, int, int]:
    parsed = parse_tile_id(tile)
    if parsed is None:
        raise ValueError(f"tile: expected z_x_y id, got {tile}")
    return parsed


def _find_image(tile: str, roots: tuple[Path, ...]) -> Path:
    return resolve_tile(tile, roots)[0]


def _image(tile: str, roots: tuple[Path, ...]) -> np.ndarray:
    with Image.open(_find_image(tile, roots)) as image:
        return np.asarray(image.convert("RGB").resize((256, 256)), dtype=np.float32) / 255.0


def _warn_duplicate_tiles(cases: list[dict], roots: tuple[Path, ...]) -> None:
    tiles = dict.fromkeys(tile for case in cases for tile in case["chain"])
    for tile in tiles:
        _path, duplicate = resolve_tile(tile, roots)
        if duplicate is not None and divergent_duplicate(duplicate):
            print(
                f"tile {tile}: divergent roots; using {duplicate['used_root']}",
                file=sys.stderr,
            )


def _footprint(ancestor: str, node: str) -> tuple[float, float, float, float]:
    za, xa, ya = _coords(ancestor)
    zn, xn, yn = _coords(node)
    delta = zn - za
    side = 256 / 2**delta
    return (xn - xa * 2**delta) * side, (yn - ya * 2**delta) * side, side, side


def _square_window(bbox: list[float]) -> tuple[float, float, float, float]:
    xmin, ymin, xmax, ymax = map(float, bbox)
    padding = max(4.0, 0.15 * max(xmax - xmin, ymax - ymin))
    side = max(xmax - xmin + 2 * padding, ymax - ymin + 2 * padding)
    center_x, center_y = (xmin + xmax) / 2, (ymin + ymax) / 2
    left, top = center_x - side / 2, center_y - side / 2
    if side <= 256:
        left = min(max(0.0, left), 256 - side)
        top = min(max(0.0, top), 256 - side)
    return left, top, side, side


def _chain(node_ids: list[str], indices: list[int]) -> tuple[str, ...]:
    return tuple(node_ids[int(index)] for index in indices)


def _site_nodes(node_ids: list[str], root: str) -> tuple[str, ...]:
    root_zoom = _coords(root)[0]
    selected = []
    for tile in node_ids:
        current = tile
        while _coords(current)[0] > root_zoom:
            current = parent_id(current)
        if current == root:
            selected.append(tile)
    return tuple(selected)


def _build_case(traversals: dict, winners: dict, spec: tuple[int, int, int]) -> dict:
    query, budget, seed = spec
    node_ids = traversals["node_ids"]
    source = traversals["cases"][str(query)]
    chain = _chain(node_ids, source["ancestors"])
    order = source["orders"][str(seed)]
    if len(order) < CAPS[budget]:
        raise ValueError(f"case {query}.orders.{seed}: expected at least {CAPS[budget]} visits, got {len(order)}")
    visited = {node_ids[int(index)] for index in order[: CAPS[budget]]}
    metadata = winners[str(query)]
    site = _site_nodes(node_ids, chain[0])
    root_zoom = _coords(chain[0])[0]
    depth = max(_coords(tile)[0] for tile in site) - root_zoom
    counts = {
        str(level): sum(tile in visited and _coords(tile)[0] - root_zoom == level for tile in site)
        for level in range(depth + 1)
    }
    return {
        "query": query,
        "budget": budget,
        "seed": seed,
        "rank": int(metadata["rank"]),
        "reached": chain[-1] in visited,
        "bbox": [float(value) for value in metadata["bbox"]],
        "crop_window": list(_square_window(metadata["bbox"])),
        "chain": chain,
        "visited": visited,
        "site": site,
        "depth": depth,
        "alive_per_level": counts,
    }


def load_values(
    cases_root: Path, winners_root: Path, specs: tuple[tuple[int, int, int], ...] = DEFAULT_CASES
) -> tuple[dict, list[dict]]:
    """Load traversal cases and return their exact plotted custody values."""
    traversals = _json(cases_root / "traversals.json")
    winners = _json(winners_root / "wins_summary.json")
    cases = [_build_case(traversals, winners, spec) for spec in specs]
    values = {
        "cases": [
            {
                key: case[key]
                for key in (
                    "query",
                    "budget",
                    "seed",
                    "rank",
                    "reached",
                    "bbox",
                    "crop_window",
                    "chain",
                    "depth",
                    "alive_per_level",
                )
            }
            for case in cases
        ]
    }
    return values, cases


def _dfs_index(node: str, root: str) -> int:
    path = []
    current = node
    while current != root:
        parent = parent_id(current)
        _, cx, cy = _coords(current)
        _, px, py = _coords(parent)
        path.append((cy - 2 * py) * 2 + cx - 2 * px)
        current = parent
    index = 0
    for quadrant in reversed(path):
        index = index * 4 + quadrant
    return index


def _draw_tree(axis: plt.Axes, case: dict) -> None:
    root, target = case["chain"][0], case["chain"][-1]
    root_zoom = _coords(root)[0]
    positions = {
        tile: ((_dfs_index(tile, root) + 0.5) / 4 ** (_coords(tile)[0] - root_zoom), -(_coords(tile)[0] - root_zoom))
        for tile in case["site"]
    }
    for highlighted in (False, True):
        for tile in case["site"]:
            parent = parent_id(tile)
            if tile == root or (tile in case["visited"]) != highlighted or parent not in positions:
                continue
            start, stop = positions[parent], positions[tile]
            axis.plot(
                (start[0], stop[0]),
                (start[1], stop[1]),
                color=BLUE if highlighted else EDGE,
                linewidth=0.7 if highlighted else 0.35,
            )
    visited = [positions[tile] for tile in case["site"] if tile in case["visited"]]
    axis.scatter([point[0] for point in visited], [point[1] for point in visited], s=3, color=BLUE, linewidth=0)
    target_x, target_y = positions[target]
    axis.scatter(
        [target_x], [target_y], s=16, facecolor=ORANGE if case["reached"] else "white", edgecolor=ORANGE, linewidth=0.8
    )
    axis.set(xlim=(-0.01, 1.01), ylim=(-case["depth"] - 0.9, 0.35))
    axis.axis("off")


def _root_level_image(case: dict, level: int, roots: tuple[Path, ...]) -> np.ndarray:
    root = case["chain"][0]
    root_image = _image(root, roots)
    if level == 0:
        return root_image
    output = root_image * DARK
    root_zoom = _coords(root)[0]
    for tile in case["site"]:
        if tile not in case["visited"] or _coords(tile)[0] - root_zoom != level:
            continue
        x, y, width, height = _footprint(root, tile)
        bounds = tuple(int(round(value)) for value in (x, y, x + width, y + height))
        kept = level == case["depth"] or any(child in case["visited"] for child in child_ids(tile))
        x0, y0, x1, y1 = bounds
        output[y0:y1, x0:x1] = root_image[y0:y1, x0:x1] * (1.0 if kept else DIM)
    return output


def _neighborhood(case: dict, ancestor: str, roots: tuple[Path, ...]) -> np.ndarray:
    target = case["chain"][-1]
    left, top, width, height = case["crop_window"]
    delta = _coords(target)[0] - _coords(ancestor)[0]
    x, y, _, _ = _footprint(ancestor, target)
    object_left, object_top = x + left / 2**delta, y + top / 2**delta
    object_width, object_height = width / 2**delta, height / 2**delta
    side = max(object_width, object_height, 4) * 3
    center_x, center_y = object_left + object_width / 2, object_top + object_height / 2
    x0, y0 = int(max(0, center_x - side / 2)), int(max(0, center_y - side / 2))
    x1, y1 = int(min(256, center_x + side / 2)), int(min(256, center_y + side / 2))
    return _image(ancestor, roots)[y0 : max(y0 + 1, y1), x0 : max(x0 + 1, x1)]


def _draw_case(figure: plt.Figure, cell, case: dict, roots: tuple[Path, ...]) -> None:
    count = len(case["chain"])
    grid = cell.subgridspec(4, count, height_ratios=(0.55, 1, 1, 0.70), hspace=0.10, wspace=0.06)
    tree_axis = figure.add_subplot(grid[0, :])
    _draw_tree(tree_axis, case)
    status = f"rank {case['rank']}" if case["reached"] else "not reached"
    tree_axis.set_title(
        f"query {case['query']}, {case['budget']}% encode, {status}",
        fontsize=7,
        color=INK if case["reached"] else ORANGE,
        loc="left",
        pad=2,
    )
    for level, ancestor in enumerate(case["chain"]):
        top = figure.add_subplot(grid[1, level])
        top.imshow(_root_level_image(case, level, roots))
        top.set_title(f"z{_coords(ancestor)[0]}", fontsize=7, pad=2)
        top.axis("off")
        path = figure.add_subplot(grid[2, level])
        path.imshow(_image(ancestor, roots))
        path.axis("off")
        zoom = figure.add_subplot(grid[3, level])
        zoom.imshow(_neighborhood(case, ancestor, roots), interpolation="nearest")
        zoom.axis("off")


def _assert_canonical_crops(cases: list[dict], winners_root: Path, tile_roots: tuple[Path, ...]) -> None:
    for case in cases:
        target = np.asarray(_image(case["chain"][-1], tile_roots) * 255, dtype=np.uint8)
        crop = crop_query(target, case["bbox"], preset="image")
        reference_path = winners_root / "true_crops" / f"q{case['query']}.jpg"
        if crop is None or not reference_path.is_file():
            raise ValueError(f"case {case['query']}: expected canonical crop reference, got missing")
        with Image.open(reference_path) as reference:
            expected_shape = np.asarray(reference.convert("RGB")).shape
        if crop.shape != expected_shape:
            raise ValueError(f"case {case['query']}.crop_shape: expected {expected_shape}, got {crop.shape}")


def _validate_custody(manifest_path: Path, values: dict, winners_root: Path, tile_roots: tuple[Path, ...]) -> None:
    specification = _json(manifest_path)
    expected = {int(case["query"]): case for case in specification["cases"]}
    for case in values["cases"]:
        frozen = expected[case["query"]]
        if list(case["chain"]) != frozen["chain"] or case["bbox"] != frozen["bbox"]:
            raise ValueError(f"case {case['query']}: expected frozen chain and bbox, got mismatch")
        hashes = [sha256_file(_find_image(tile, tile_roots)) for tile in case["chain"]]
        if hashes != frozen["tile_sha256"]:
            raise ValueError(f"case {case['query']}.tile_sha256: expected frozen hashes, got mismatch")
        crop_path = winners_root / "true_crops" / f"q{case['query']}.jpg"
        actual_crop = sha256_file(crop_path)
        if actual_crop != frozen["crop_sha256"]:
            raise ValueError(f"case {case['query']}.crop_sha256: expected {frozen['crop_sha256']}, got {actual_crop}")


def render(
    cases_root: Path,
    winners_root: Path,
    tile_roots: tuple[Path, ...],
    output: Path,
    *,
    specs: tuple[tuple[int, int, int], ...] = DEFAULT_CASES,
    custody_manifest: Path | None = None,
) -> dict:
    """Render the three traversal cases and return exact case values."""
    apply_style()
    values, cases = load_values(cases_root, winners_root, specs)
    _warn_duplicate_tiles(cases, tile_roots)
    _assert_canonical_crops(cases, winners_root, tile_roots)
    if custody_manifest is not None:
        _validate_custody(custody_manifest, values, winners_root, tile_roots)
    figure = plt.figure(figsize=(7.2, 2.75 * len(cases)), dpi=220)
    grid = figure.add_gridspec(len(cases), 1, hspace=0.14, left=0.085, right=0.995, top=0.97, bottom=0.01)
    for index, case in enumerate(cases):
        _draw_case(figure, grid[index, 0], case, tile_roots)
    save_figure(figure, output, bbox_inches="tight")
    plt.close(figure)
    return values


__all__ = ["DEFAULT_CASES", "load_specs", "load_values", "render"]

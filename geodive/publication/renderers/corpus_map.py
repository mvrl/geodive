"""Render the two-corpus world map and a representative quadtree stack."""

from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from geodive.publication.renderers.style import MUTED, ORANGE, apply_style, save_figure

REQUIRED_GIT = {"node_id", "zoom", "depth", "tree", "answer_mask"}
REQUIRED_DENSE = {"gallery_id", "zoom", "depth", "tree", "is_leaf"}


def _load_tiles(path: Path, id_column: str, required: set[str]) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path, dtype={id_column: "string"})
    except OSError as exc:
        raise ValueError(f"input: expected readable CSV, got {path}") from exc
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path.name}: expected columns {sorted(required)}, got missing {missing}")
    parts = frame[id_column].str.split("_", expand=True)
    if parts.shape[1] != 3:
        raise ValueError(f"{path.name}.{id_column}: expected z_x_y ids, got malformed values")
    frame = frame.copy()
    frame[["_tile_z", "_tile_x", "_tile_y"]] = parts.astype(np.int64).to_numpy()
    if not np.array_equal(frame["_tile_z"].to_numpy(), frame["zoom"].to_numpy(dtype=np.int64)):
        raise ValueError(f"{path.name}.zoom: expected tile-id zooms, got disagreement")
    return frame


def _centers(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    zoom = frame["_tile_z"].to_numpy(dtype=np.int64)
    x = frame["_tile_x"].to_numpy(dtype=np.float64)
    y = frame["_tile_y"].to_numpy(dtype=np.float64)
    scale = np.power(2.0, zoom)
    longitude = (x + 0.5) / scale * 360.0 - 180.0
    latitude = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * (y + 0.5) / scale))))
    return longitude, latitude


def _digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.asarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


def load_values(git_path: Path, dense_path: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate both node censuses and return plotted-value custody fields."""
    git = _load_tiles(git_path, "node_id", REQUIRED_GIT)
    dense = _load_tiles(dense_path, "gallery_id", REQUIRED_DENSE)
    gallery = git.loc[git["answer_mask"] == 1].copy()
    sizes = (
        dense.groupby("tree", as_index=False)
        .size()
        .sort_values(
            ["size", "tree"],
            ascending=[False, True],
            kind="stable",
        )
    )
    tree_id = sizes.iloc[0]["tree"]
    tree = dense.loc[dense["tree"] == tree_id].copy()
    roots = dense.loc[dense["depth"] == dense["depth"].min()].copy()
    git_lon, git_lat = _centers(gallery)
    dense_lon, dense_lat = _centers(roots)
    values = {
        "git_gallery_count": len(gallery),
        "dense_tile_count": len(dense),
        "dense_tree_count": int(dense["tree"].nunique()),
        "chosen_tree": str(tree_id),
        "chosen_zoom_counts": {str(int(key)): int(value) for key, value in tree.groupby("zoom").size().items()},
        "git_center_sha256": _digest(git_lon, git_lat),
        "dense_root_center_sha256": _digest(dense_lon, dense_lat),
    }
    return values, gallery, dense, tree


def _world_axis(axis: plt.Axes) -> None:
    axis.set(xlim=(-180, 180), ylim=(-62, 82), facecolor="#fbfcfc")
    axis.set_xticks(
        [-180, -120, -60, 0, 60, 120, 180], labels=["180 W", "120 W", "60 W", "0", "60 E", "120 E", "180 E"]
    )
    axis.set_yticks([-60, -30, 0, 30, 60], labels=["60 S", "30 S", "0", "30 N", "60 N"])
    axis.grid(color="#d2d9dd", linewidth=0.45, linestyle=(0, (1.5, 2.5)), zorder=0)
    axis.tick_params(length=0, labelsize=5.8, colors=MUTED, pad=1.5)
    for spine in axis.spines.values():
        spine.set_color("#aab3b8")
        spine.set_linewidth(0.65)


def _map_legend(axis: plt.Axes, gallery: pd.DataFrame, dense: pd.DataFrame) -> None:
    handles = [
        Line2D(
            [],
            [],
            marker="h",
            linestyle="none",
            markersize=5.2,
            markerfacecolor="#4a4a4a",
            markeredgecolor="none",
            label=f"Git-10M - {len(gallery):,} gallery tiles (grey = log density)",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=4,
            markerfacecolor=ORANGE,
            markeredgecolor="white",
            markeredgewidth=0.3,
            label=f"Dense500 - {dense['tree'].nunique():,} quadtrees, {len(dense):,} tiles",
        ),
    ]
    legend = axis.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.005, 0.005),
        fontsize=5.9,
        handletextpad=0.5,
        borderpad=0.42,
        labelspacing=0.4,
        framealpha=0.96,
        edgecolor="#c9d0d4",
    )
    legend.get_frame().set_linewidth(0.55)


def _draw_map(axis: plt.Axes, gallery: pd.DataFrame, dense: pd.DataFrame, tree_id: object) -> None:
    _world_axis(axis)
    git_lon, git_lat = _centers(gallery)
    roots = dense.loc[dense["depth"] == dense["depth"].min()].copy()
    dense_lon, dense_lat = _centers(roots)
    axis.hexbin(
        git_lon,
        git_lat,
        gridsize=(110, 46),
        extent=(-180, 180, -62, 82),
        bins="log",
        mincnt=1,
        cmap="Greys",
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    axis.scatter(
        dense_lon, dense_lat, s=11, marker="o", facecolor=ORANGE, edgecolor="white", linewidth=0.3, alpha=0.92, zorder=3
    )
    selected = roots.loc[roots["tree"].astype(str) == str(tree_id)].iloc[[0]]
    root_lon, root_lat = _centers(selected)
    axis.scatter(root_lon, root_lat, s=70, marker="o", facecolor="none", edgecolor=ORANGE, linewidth=1.1, zorder=4)
    axis.annotate(
        "the quadtree\ndrawn in (B)",
        xy=(root_lon[0], root_lat[0]),
        xytext=(root_lon[0] - 6, root_lat[0] + 34),
        ha="right",
        va="center",
        fontsize=5.9,
        color=ORANGE,
        arrowprops={"arrowstyle": "-", "color": ORANGE, "linewidth": 0.55},
    )
    _map_legend(axis, gallery, dense)
    axis.set_title("(A)  where the two corpora sit on the globe", loc="left", pad=4.5)


def _cell(row: pd.Series, root: tuple[int, int, int]) -> tuple[float, float, float, float]:
    root_z, root_x, root_y = root
    zoom = int(row["_tile_z"])
    scale = 2 ** (zoom - root_z)
    local_x = int(row["_tile_x"]) - root_x * scale
    local_y = int(row["_tile_y"]) - root_y * scale
    return local_x / scale, (local_x + 1) / scale, 1 - (local_y + 1) / scale, 1 - local_y / scale


def _project(u: float, v: float, stack: int) -> tuple[float, float]:
    return u + 0.22 * v + 0.035 * stack, 0.42 * v + 0.68 * stack


def _draw_level(axis: plt.Axes, level: pd.DataFrame, root: tuple[int, int, int], zoom: int, stack: int, color) -> None:
    for _, row in level.iterrows():
        u0, u1, v0, v1 = _cell(row, root)
        corners = [_project(u0, v0, stack), _project(u1, v0, stack), _project(u1, v1, stack), _project(u0, v1, stack)]
        axis.add_patch(
            Polygon(
                corners,
                closed=True,
                facecolor=(*color[:3], 0.18),
                edgecolor=(*color[:3], 0.75),
                linewidth=0.35,
                zorder=3 + stack,
            )
        )
    x, y = _project(-0.10, 0.5, stack)
    axis.text(x, y, f"z{zoom}", ha="right", va="center", fontsize=6.6, fontweight="bold", color=(*color[:3], 1.0))
    suffix = "" if len(level) == 1 else "s"
    axis.text(x, y - 0.18, f"{len(level)} tile{suffix}", ha="right", va="center", fontsize=5.5, color=MUTED)


def _draw_links(
    axis: plt.Axes, tree: pd.DataFrame, root: tuple[int, int, int], zooms: list[int], stack: dict[int, int]
) -> None:
    for parent_zoom, child_zoom in zip(zooms[:-1], zooms[1:]):
        parents = tree.loc[tree["zoom"] == parent_zoom]
        lookup = {(int(row["_tile_x"]), int(row["_tile_y"])): row for _, row in parents.iterrows()}
        for _, child in tree.loc[tree["zoom"] == child_zoom].iterrows():
            parent = lookup.get((int(child["_tile_x"]) // 2, int(child["_tile_y"]) // 2))
            if parent is None:
                continue
            pcell, ccell = _cell(parent, root), _cell(child, root)
            pcenter = _project((pcell[0] + pcell[1]) / 2, (pcell[2] + pcell[3]) / 2, stack[parent_zoom])
            ccenter = _project((ccell[0] + ccell[1]) / 2, (ccell[2] + ccell[3]) / 2, stack[child_zoom])
            axis.plot(
                (pcenter[0], ccenter[0]),
                (pcenter[1], ccenter[1]),
                color="#718c9d",
                linewidth=0.28,
                alpha=0.22,
                zorder=1,
            )


def _draw_cube(axis: plt.Axes, tree: pd.DataFrame) -> None:
    root_row = tree.sort_values(["depth", "zoom"]).iloc[0]
    root = tuple(int(root_row[name]) for name in ("_tile_z", "_tile_x", "_tile_y"))
    all_zooms = sorted(tree["zoom"].astype(int).unique())
    zooms = all_zooms[-min(5, len(all_zooms)) :]
    stack = {zoom: len(zooms) - 1 - index for index, zoom in enumerate(zooms)}
    colors = plt.cm.Blues(np.linspace(0.50, 0.90, len(zooms)))
    _draw_links(axis, tree, root, zooms, stack)
    for zoom, color in zip(zooms, colors):
        _draw_level(axis, tree.loc[tree["zoom"] == zoom], root, zoom, stack[zoom], color)
    top_y = _project(0.5, 0.5, stack[zooms[0]])[1]
    bottom_y = _project(0.5, 0.5, stack[zooms[-1]])[1]
    axis.annotate(
        "",
        xy=(1.42, bottom_y + 0.12),
        xytext=(1.42, top_y - 0.12),
        arrowprops={"arrowstyle": "-|>", "color": MUTED, "linewidth": 0.7},
    )
    axis.text(1.48, (top_y + bottom_y) / 2, "each tile\nsplits into 4", fontsize=6, color=MUTED, va="center")
    axis.set(xlim=(-0.34, 2.16 + 0.035 * (len(zooms) - 1)), ylim=(-0.52, 0.68 * (len(zooms) - 1) + 0.62))
    axis.axis("off")
    axis.set_title("(B)  one gallery quadtree, level by level", loc="left", pad=4.5)
    axis.text(
        0.42,
        -0.44,
        "only tiles that exist in the gallery are drawn;\nhairlines link each parent tile to its four children",
        ha="center",
        va="bottom",
        fontsize=6,
        color=MUTED,
    )


def render(git_path: Path, dense_path: Path, output: Path) -> dict:
    """Render the corpus map and return exact input-derived plot custody."""
    apply_style()
    values, gallery, dense, tree = load_values(git_path, dense_path)
    figure, (map_axis, cube_axis) = plt.subplots(
        1,
        2,
        figsize=(7.4, 3.15),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.42, 1.0]},
        facecolor="white",
    )
    _draw_map(map_axis, gallery, dense, values["chosen_tree"])
    _draw_cube(cube_axis, tree)
    save_figure(figure, output)
    plt.close(figure)
    return values


__all__ = ["load_values", "render"]

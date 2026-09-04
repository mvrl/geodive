"""Render paired image-query and text-query budget frontiers."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

from geodive.publication.renderers.style import (
    BLUE,
    GREEN,
    GRID,
    INK,
    MUTED,
    PURPLE,
    SKY,
    YELLOW,
    apply_style,
    clean_axis,
    save_figure,
)

IMAGE_METRIC = "R@10"
TEXT_METRIC = "R@50"
IMAGE_TICKS = (1.5, 2, 3, 5, 10, 25, 60, 100)
TEXT_TICKS = (2, 3, 5, 10, 25, 50)


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"input: expected readable JSON, got {path}") from exc


def _series(table: dict, metric: str) -> dict[str, list[float]]:
    points = sorted((float(budget), float(cell[metric])) for budget, cell in table.items())
    if not points:
        raise ValueError(f"series.{metric}: expected non-empty points, got empty")
    if any(not math.isfinite(value) for point in points for value in point):
        raise ValueError(f"series.{metric}: expected finite points, got {points}")
    return {"x": [point[0] for point in points], "y": [point[1] for point in points]}


def _policy_series(path: Path, arm: str, metric: str) -> dict[str, list[float]]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.DictReader(handle) if row["arm"] == arm]
    except OSError as exc:
        raise ValueError(f"policy: expected readable CSV, got {path}") from exc
    points = sorted((float(row["pct"]), float(row[metric])) for row in rows)
    if not points:
        raise ValueError(f"series.{arm}.{metric}: expected non-empty points, got empty")
    if any(not math.isfinite(value) for point in points for value in point):
        raise ValueError(f"series.{arm}.{metric}: expected finite points, got {points}")
    return {"x": [point[0] for point in points], "y": [point[1] for point in points]}


def _image_values(unified: Path, crop: Path, policy: Path, basis: str) -> dict:
    sweep = _json(unified / "budget_sweep.json")["table"]
    adaptive = _json(unified / "adaptive_maxsim.json")
    image = {
        name: _series(sweep[name], IMAGE_METRIC)
        for name in ("oracle", "cosine", "zoomeye_b00", "direct_pinball", "sizeaware")
    }
    image["otm"] = _series(_json(policy / "otm_fullgrid.json")["table"]["otm_r0"], IMAGE_METRIC)
    image["behavior_cloning"] = _policy_series(crop / "policy_table_v1.csv", "rl_pointer_bc", IMAGE_METRIC)
    if basis == "nine_cell":
        value = _json(unified / "size_stratified_policy.json")["table"]["rl_pointer_bc"]["all"][IMAGE_METRIC]
        index = image["behavior_cloning"]["x"].index(5.0)
        image["behavior_cloning"]["y"][index] = float(value)
    stop = adaptive["table"]["sizeaware"]
    image["adaptive"] = {"x": [stop["mean_encode_pct"]], "y": [stop["plain"][IMAGE_METRIC]]}
    image["exhaustive"] = float(adaptive["exhaustive_cosine"][IMAGE_METRIC])
    return image


def _text_values(text: Path) -> dict:
    gallery = _json(text / "gallery_s74_ext.json")["table"]
    tables = {
        "oracle": gallery["oracle"],
        "cosine": gallery["cosine"],
        "zoomeye": gallery["zoomeye_b04"],
        "scalar": gallery["direct_pinball"],
        "geodive": gallery["sizeaware"],
        "otm": _json(text / "otm_text_s74_ext.json")["table"]["otm_r0"],
        "behavior_cloning": _json(text / "rlp_text_s74.json")["table"]["rl_pointer_bc"],
    }
    values = {name: _series(table, TEXT_METRIC) for name, table in tables.items()}
    stop = _json(text / "adaptive_s74.json")["table"]["sizeaware"]
    values["adaptive"] = {"x": [stop["avg_encode_pct"]], "y": [stop[TEXT_METRIC]]}
    values["exhaustive"] = float(gallery["oracle"]["25.0"][TEXT_METRIC])
    return values


def load_values(unified: Path, crop: Path, policy: Path, text: Path, *, basis: str) -> dict:
    """Load every plotted frontier point for the selected basis."""
    if basis not in {"submitted", "nine_cell"}:
        raise ValueError(f"basis: expected submitted or nine_cell, got {basis}")
    return {"basis": basis, "image": _image_values(unified, crop, policy, basis), "text": _text_values(text)}


def _plot_series(
    axis: plt.Axes, series: dict, *, label: str, color: str, marker: str, linewidth: float, linestyle="-"
) -> None:
    axis.plot(
        series["x"],
        series["y"],
        marker=marker,
        markersize=3.6 if linewidth > 1.5 else 2.8,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        label=label,
        zorder=5 if linewidth > 1.5 else 3,
    )


def _image_panel(axis: plt.Axes, values: dict) -> None:
    axis.axhline(values["exhaustive"], color=GRID, linewidth=1.1)
    axis.text(
        125,
        values["exhaustive"] + 1.6,
        f"exhaustive cosine ({values['exhaustive']:.1f})",
        fontsize=6,
        color=MUTED,
        ha="right",
    )
    specs = (
        ("oracle", "Oracle (ceiling)", INK, "", 0.9, ":"),
        ("cosine", "Cosine", SKY, "v", 0.9, "-"),
        ("zoomeye_b00", "ZoomEye schedule", GREEN, "s", 0.9, "-"),
        ("direct_pinball", "Scalar bound", PURPLE, "D", 0.9, "-"),
        ("sizeaware", "GeoDIVE (ours)", BLUE, "o", 1.8, "-"),
        ("otm", "OTM", YELLOW, "^", 0.9, "-"),
        ("behavior_cloning", "Behavior cloning", YELLOW, "o", 0.7, ":"),
    )
    for key, label, color, marker, width, linestyle in specs:
        _plot_series(axis, values[key], label=label, color=color, marker=marker, linewidth=width, linestyle=linestyle)
    axis.plot(
        values["adaptive"]["x"],
        values["adaptive"]["y"],
        marker="*",
        markersize=11,
        color=BLUE,
        markeredgecolor=INK,
        linestyle="none",
        label="GeoDIVE + adaptive stop",
    )
    axis.set(
        xscale="log",
        xlim=(1.35, 135),
        ylim=(20, 101),
        ylabel=IMAGE_METRIC,
        title="Image query",
        xlabel="encode budget (% of gallery, log scale)",
    )
    axis.set_xticks(IMAGE_TICKS, labels=["1.5", "2", "3", "5", "10", "25", "60", "100"])
    axis.set_yticks([20, 40, 60, 80, 100])


def _text_panel(axis: plt.Axes, values: dict) -> None:
    axis.axhline(values["exhaustive"], color=GRID, linewidth=1.1)
    axis.text(
        52,
        values["exhaustive"] + 0.84,
        f"exhaustive cosine ({values['exhaustive']:.1f})",
        fontsize=6,
        color=MUTED,
        ha="right",
    )
    specs = (
        ("oracle", "Oracle (ceiling)", INK, "", 0.9, ":"),
        ("cosine", "Cosine", SKY, "v", 0.9, "-"),
        ("zoomeye", "ZoomEye schedule", GREEN, "s", 0.9, "-"),
        ("otm", "OTM", YELLOW, "^", 0.9, "-"),
        ("scalar", "Scalar bound", PURPLE, "D", 0.9, "-"),
        ("geodive", "GeoDIVE (ours)", BLUE, "o", 1.8, "-"),
        ("behavior_cloning", "Behavior cloning", YELLOW, "o", 0.7, ":"),
    )
    for key, label, color, marker, width, linestyle in specs:
        _plot_series(axis, values[key], label=label, color=color, marker=marker, linewidth=width, linestyle=linestyle)
    axis.plot(
        values["adaptive"]["x"],
        values["adaptive"]["y"],
        marker="*",
        markersize=11,
        color=BLUE,
        markeredgecolor=INK,
        linestyle="none",
        label="GeoDIVE + adaptive stop",
    )
    axis.set(
        xscale="log",
        xlim=(1.8, 56),
        ylim=(8, 50),
        ylabel=TEXT_METRIC,
        title="Text query",
        xlabel="encode budget (% of gallery, log scale)",
    )
    axis.set_xticks(TEXT_TICKS, labels=["2", "3", "5", "10", "25", "50"])
    axis.set_yticks([10, 20, 30, 40, 50])


def _legend(figure: plt.Figure, axes: tuple[plt.Axes, plt.Axes]) -> None:
    order = (
        "GeoDIVE (ours)",
        "Scalar bound",
        "Cosine",
        "OTM",
        "ZoomEye schedule",
        "Behavior cloning",
        "GeoDIVE + adaptive stop",
        "Oracle (ceiling)",
    )
    handles = {}
    for axis in axes:
        axis_handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(axis_handles, labels):
            handles.setdefault(label, handle)
    labels = [label for label in order if label in handles]
    figure.legend(
        [handles[label] for label in labels],
        labels,
        fontsize=6,
        loc="lower center",
        frameon=False,
        ncol=4,
        handlelength=1.4,
        columnspacing=0.9,
        bbox_to_anchor=(0.5, -0.005),
    )


def render(unified: Path, crop: Path, policy: Path, text: Path, output: Path, *, basis: str) -> dict:
    """Render the paired frontier and return all plotted values."""
    apply_style()
    values = load_values(unified, crop, policy, text, basis=basis)
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), facecolor="white")
    _image_panel(axes[0], values["image"])
    _text_panel(axes[1], values["text"])
    for axis in axes:
        clean_axis(axis)
    _legend(figure, axes)
    figure.tight_layout(pad=0.35, rect=(0, 0.13, 1, 1), w_pad=1.4)
    save_figure(figure, output)
    plt.close(figure)
    return values


__all__ = ["load_values", "render"]

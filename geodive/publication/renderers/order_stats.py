"""Render the measured subtree order-statistic gap schematic."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from geodive.publication.renderers.style import GRID, INK, MUTED, ORANGE, apply_style, save_figure

BUCKETS = ("2-8", "8-32", "32-128", "128-512")


def load_values(crop_root: Path) -> dict:
    """Load the four plotted empirical calibration rows."""
    path = crop_root / "true_blom_calibration.json"
    try:
        calibration = json.loads(path.read_text(encoding="utf-8"))["buckets"]
        rows = [
            {"bucket": bucket, "n": calibration[bucket]["n_geometric_mean"], "kappa": calibration[bucket]["kappa_emp"]}
            for bucket in BUCKETS
        ]
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"calibration: expected four measured buckets, got {path}") from exc
    return {"rows": rows}


def _draw_row(axis: plt.Axes, row: dict, x: np.ndarray) -> None:
    density = np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)
    axis.fill_between(x, 0, density, color="#9AA5AE", alpha=0.55, linewidth=0)
    axis.axvspan(-1, 1, color=GRID, alpha=0.6, linewidth=0, zorder=0)
    axis.axvline(0, color=INK, linewidth=0.7, linestyle=(0, (2, 2)))
    maximum = float(row["kappa"])
    axis.add_patch(
        FancyArrowPatch(
            (0, 0.16), (maximum - 0.05, 0.16), arrowstyle="-|>", mutation_scale=8, color=INK, linewidth=1.1, zorder=5
        )
    )
    axis.bar([maximum], [0.30], width=0.16, color=ORANGE, zorder=6)
    axis.text(
        maximum / 2,
        0.325,
        f"$\\kappa(n)\\,\\sigma$, $\\kappa$={maximum:.2f}",
        ha="center",
        va="bottom",
        fontsize=6.4,
        color=INK,
    )
    axis.text(-3.4, 0.28, f"$n\\approx${row['n']:g}\n(tiles {row['bucket']})", fontsize=6.4, color=MUTED, va="top")
    axis.set(ylim=(0, 0.42), xlim=(-3.5, 4.2), yticks=[])
    axis.tick_params(axis="x", labelsize=6.5)
    for name in ("top", "right", "left"):
        axis.spines[name].set_visible(False)
    axis.spines["bottom"].set_color(MUTED)


def render(crop_root: Path, output: Path) -> dict:
    """Render the order-statistic layout and return plotted values."""
    apply_style()
    values = load_values(crop_root)
    figure, axes = plt.subplots(4, 1, figsize=(3.5, 2.9), dpi=220, sharex=True)
    x = np.linspace(-3.5, 4.2, 400)
    for axis, row in zip(axes, values["rows"]):
        _draw_row(axis, row, x)
    axes[0].text(-1.05, 0.34, "$\\mu\\pm\\sigma$", ha="right", va="bottom", fontsize=6.6, color=INK)
    axes[0].text(
        values["rows"][0]["kappa"] + 0.18, 0.15, "expected max", ha="left", va="center", fontsize=6.4, color=ORANGE
    )
    axes[-1].set_xlabel(
        "descendant similarity, standardized by the subtree's $\\mu$ and $\\sigma$", fontsize=6.8, color=INK
    )
    figure.tight_layout(pad=0.3, h_pad=0.4)
    save_figure(figure, output)
    plt.close(figure)
    return values


__all__ = ["load_values", "render"]

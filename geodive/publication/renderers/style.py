"""Centralize the compact paper-figure style and atomic saves."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#20272D"
MUTED = "#66717A"
GRID = "#D8DDE1"
BLUE = "#0072B2"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
ORANGE = "#D55E00"
YELLOW = "#E69F00"
GREEN = "#009E73"


def apply_style() -> None:
    """Apply the shared sans-serif, editable-font style."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "axes.titlesize": 8.0,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def clean_axis(axis: plt.Axes) -> None:
    """Apply common ticks, grid, and visible-spine conventions."""
    axis.tick_params(labelsize=7)
    axis.grid(True, which="major", color=GRID, linewidth=0.5, zorder=0)
    for name in ("top", "right"):
        axis.spines[name].set_visible(False)
    for name in ("left", "bottom"):
        axis.spines[name].set_color(MUTED)
    axis.minorticks_off()


def save_figure(figure: plt.Figure, path: str | Path, *, bbox_inches=None) -> None:
    """Atomically save one Matplotlib figure as a PDF."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=f".{target.name}.", suffix=".pdf", delete=False
        ) as handle:
            temporary = Path(handle.name)
        figure.savefig(temporary, format="pdf", bbox_inches=bbox_inches)
        os.replace(temporary, target)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


__all__ = [
    "BLUE",
    "GREEN",
    "GRID",
    "INK",
    "MUTED",
    "ORANGE",
    "PURPLE",
    "SKY",
    "YELLOW",
    "apply_style",
    "clean_axis",
    "save_figure",
]

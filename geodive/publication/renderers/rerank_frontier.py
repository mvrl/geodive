"""Render the plain and late-interaction retrieval frontiers."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from geodive.publication.renderers.style import BLUE, GRID, INK, MUTED, SKY, apply_style, save_figure

BUDGETS = (1.5, 2.0, 3.0, 5.0, 10.0, 25.0, 40.0, 60.0)
COSINE_BUDGETS = BUDGETS[:6]


def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"input: expected readable JSON, got {path}") from exc


def _cell(table: dict, budget: float) -> dict:
    return table.get(f"{budget:g}") or table.get(f"{budget:.1f}")


def _geodive(metric: str, sweep: dict, lowhigh: dict) -> tuple[list[float], list[float]]:
    plain, maxsim = [], []
    for budget in BUDGETS:
        sweep_cell = _cell(sweep, budget)
        plain.append(sweep_cell[metric])
        rerank_cell = sweep_cell if budget in {5.0, 10.0} else _cell(lowhigh, budget)
        maxsim.append(rerank_cell["maxsim"][metric])
    return plain, maxsim


def load_values(unified_root: Path, crop_root: Path) -> dict:
    """Load every plotted series and the warm cosine top-200 MaxSim ceiling."""
    sweep = _json(unified_root / "budget_sweep.json")["table"]["sizeaware"]
    lowhigh = _json(unified_root / "rerank_lowhigh_maxsim_cells.json")["table"]
    adaptive = _json(unified_root / "adaptive_maxsim.json")
    all_arms = _json(unified_root / "rerank_all_arms" / "summary.json")["table"]
    ceiling = _json(crop_root / "exhaustive_maxsim.json")["warm_cosine_top200_then_maxsim"]
    values = {"budgets": list(BUDGETS), "cosine_budgets": list(COSINE_BUDGETS)}
    for metric in ("R@1", "R@10"):
        values[f"plain_{metric}"], values[f"maxsim_{metric}"] = _geodive(metric, sweep, lowhigh)
        values[f"cosine_maxsim_{metric}"] = [
            _cell(all_arms["cosine"], value)["maxsim"][metric] for value in COSINE_BUDGETS
        ]
    values["exhaustive_cosine"] = adaptive["exhaustive_cosine"]
    values["exhaustive_late_interaction"] = {metric: ceiling[metric] for metric in ("R@1", "R@10")}
    star = adaptive["table"]["sizeaware"]
    values["adaptive"] = {
        "budget": star["mean_encode_pct"],
        "R@1": star["maxsim"]["R@1"],
        "R@10": star["maxsim"]["R@10"],
    }
    return values


def _draw_panel(axis: plt.Axes, metric: str, values: dict, limits: tuple[int, int]) -> None:
    ceiling = values["exhaustive_late_interaction"][metric]
    cosine = values["exhaustive_cosine"][metric]
    axis.set_xscale("log")
    axis.axhline(ceiling, color=INK, linewidth=0.8, linestyle=(0, (2, 2)), zorder=2)
    axis.text(70, ceiling + 1.5, f"exhaustive + late interaction ({ceiling:.1f})", fontsize=6.2, ha="right")
    axis.axhline(cosine, color=MUTED, linewidth=0.8, zorder=2)
    axis.text(70, cosine + 1.3, f"exhaustive cosine ({cosine:.1f})", fontsize=6.2, color=MUTED, ha="right")
    axis.plot(
        BUDGETS,
        values[f"plain_{metric}"],
        color=BLUE,
        linewidth=1.2,
        linestyle=(0, (4, 2)),
        marker="v",
        markersize=3.2,
        label="GeoDIVE",
        zorder=4,
    )
    axis.plot(
        BUDGETS,
        values[f"maxsim_{metric}"],
        color=BLUE,
        linewidth=2.0,
        marker="o",
        markersize=4,
        label="GeoDIVE + late interaction",
        zorder=6,
    )
    axis.plot(
        COSINE_BUDGETS,
        values[f"cosine_maxsim_{metric}"],
        color=SKY,
        linewidth=1.3,
        linestyle=(0, (1, 1.2)),
        marker="s",
        markersize=3.2,
        markerfacecolor="white",
        label="cosine descent + late interaction",
        zorder=3,
    )
    star = values["adaptive"]
    axis.plot(
        [star["budget"]],
        [star[metric]],
        marker="*",
        markersize=11,
        markerfacecolor=BLUE,
        markeredgecolor=INK,
        linestyle="none",
        label="adaptive stop + late interaction",
        zorder=7,
    )
    axis.set(xlim=(1.4, 75), ylim=limits, ylabel=metric, xlabel="encode budget (% of gallery, log scale)")
    axis.set_xticks([1.5, 2, 3, 5, 10, 25, 60], labels=["1.5", "2", "3", "5", "10", "25", "60"])
    axis.grid(True, color=GRID, linewidth=0.5, alpha=0.7)
    axis.tick_params(labelsize=7)
    for name in ("top", "right"):
        axis.spines[name].set_visible(False)
    axis.minorticks_off()


def render(unified_root: Path, crop_root: Path, output: Path) -> dict:
    """Render the paired reranking frontier and return plotted values."""
    apply_style()
    values = load_values(unified_root, crop_root)
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), dpi=200)
    _draw_panel(axes[0], "R@1", values, (10, 95))
    _draw_panel(axes[1], "R@10", values, (18, 103))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        fontsize=6.5,
        loc="lower center",
        frameon=False,
        ncol=4,
        handlelength=1.6,
        columnspacing=1.1,
        bbox_to_anchor=(0.5, -0.005),
    )
    figure.tight_layout(pad=0.4, rect=(0, 0.09, 1, 1), w_pad=1.2)
    save_figure(figure, output)
    plt.close(figure)
    return values


__all__ = ["load_values", "render"]

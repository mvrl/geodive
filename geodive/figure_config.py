"""Define the figure-stage configuration without expanding the central schema module."""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

from geodive.config import ConfigError, ScriptConfig, load_typed_config

FIGURE_ASSETS = {
    "m_f1", "m_f2", "m_f3", "m_f4", "m_f5", "s_f1", "s_f2", "s_f3", "s_f4",
}


@dataclass(frozen=True)
class FigureInputs:
    """Locate figure inputs relative to the result or repository root."""

    unified: str
    crop: str
    policy: str
    text: str
    qualitative: str
    money_manifest: str
    money_cases: str
    money_winners: str
    money_tiles: tuple[str, ...]
    corpus_git: str
    corpus_dense: str
    reference_root: str


@dataclass(frozen=True)
class RenderTolerances:
    """Configure plotted-value and raster-structure checks."""

    value_absolute: float
    structural_minimum: float
    raster_dpi: int


@dataclass(frozen=True, kw_only=True)
class FigureConfig(ScriptConfig):
    """Configure generated and static paper-figure rendering."""

    asset_ids: tuple[str, ...]
    pareto_basis: str
    input_manifest: str
    static_root: str
    static_manifest: str
    inputs: FigureInputs
    render_tolerances: RenderTolerances

    def __post_init__(self) -> None:
        validate_figure_config(self)


def validate_figure_config(config: FigureConfig) -> None:
    """Reject unsupported assets, bases, and comparison tolerances."""
    unknown = sorted(set(config.asset_ids).difference(FIGURE_ASSETS))
    if unknown:
        raise ConfigError(f"asset_ids: expected registered figure ids, got {unknown}")
    if len(set(config.asset_ids)) != len(config.asset_ids):
        raise ConfigError("asset_ids: expected unique ids, got duplicates")
    if config.pareto_basis not in {"submitted", "nine_cell"}:
        raise ConfigError(f"pareto_basis: expected submitted or nine_cell, got {config.pareto_basis}")
    tolerance = config.render_tolerances
    if tolerance.value_absolute < 0:
        raise ConfigError(f"render_tolerances.value_absolute: expected non-negative, got {tolerance.value_absolute}")
    if not 0 <= tolerance.structural_minimum <= 1:
        raise ConfigError(
            "render_tolerances.structural_minimum: expected value in [0, 1], "
            f"got {tolerance.structural_minimum}"
        )
    if tolerance.raster_dpi <= 0:
        raise ConfigError(f"render_tolerances.raster_dpi: expected positive integer, got {tolerance.raster_dpi}")


def load_figure_config(path: str | Path) -> FigureConfig:
    """Load one publication-figure recipe."""
    return load_typed_config(path, FigureConfig)


__all__ = [
    "FIGURE_ASSETS", "FigureConfig", "FigureInputs", "RenderTolerances",
    "load_figure_config", "validate_figure_config",
]

"""Typed recipe for publication figures."""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

from geodive.config import ConfigError, ScriptConfig, load_typed_config
from geodive.publication.assets import FIGURE_FILENAMES

FIGURE_MACHINE_IDS = set(FIGURE_FILENAMES)
FIGURE_ASSETS = FIGURE_MACHINE_IDS


@dataclass(frozen=True)
class FigureInputs:
    """Locate figure results plus qualitative, corpus, custody, and reference inputs."""

    unified_results_root: str
    crop_results_root: str
    policy_results_root: str
    text_results_root: str
    qualitative: str
    traversal_custody_manifest: str
    traversal_cases_root: str
    traversal_winners_root: str
    traversal_tile_roots: tuple[str, ...]
    corpus_git: str
    corpus_dense: str
    reference_root: str


@dataclass(frozen=True)
class RenderTolerances:
    """Configure raster-structure checks."""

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
    unknown = sorted(set(config.asset_ids).difference(FIGURE_MACHINE_IDS))
    if unknown:
        raise ConfigError(f"asset_ids: expected registered figure ids, got {unknown}")
    if len(set(config.asset_ids)) != len(config.asset_ids):
        raise ConfigError("asset_ids: expected unique ids, got duplicates")
    if config.pareto_basis not in {"submitted", "nine_cell"}:
        raise ConfigError(f"pareto_basis: expected submitted or nine_cell, got {config.pareto_basis}")
    tolerance = config.render_tolerances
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
    "FIGURE_ASSETS", "FIGURE_MACHINE_IDS", "FigureConfig", "FigureInputs",
    "RenderTolerances", "load_figure_config", "validate_figure_config",
]

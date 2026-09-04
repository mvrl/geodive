"""Typed recipes for bound-head fitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from geodive.config import ConfigError, ScriptConfig, load_typed_config

FIT_DEFAULTS = {
    "loss": {"kind": "default"},
    "sample_sizes": {"positives": 2048, "descendants": 24},
    "epochs": 400,
}


@dataclass(frozen=True)
class FoldOptions:
    """Configure site-blocked folds."""

    k: int
    seeds: tuple[int, ...]
    val_frac: float
    strict_nodes: bool


@dataclass(frozen=True)
class FitLossOptions:
    """Configure one fitted-head loss."""

    kind: str
    quantile: float


@dataclass(frozen=True)
class SampleSizeOptions:
    """Configure fit sample counts."""

    positives: int
    descendants: int


@dataclass(frozen=True)
class FitOptimizerOptions:
    """Configure fitted-head optimization."""

    learning_rate: float


@dataclass(frozen=True, kw_only=True)
class FitConfig(ScriptConfig):
    """Configure bound-head fitting."""

    head_spec: str
    folds: FoldOptions
    loss: FitLossOptions
    sample_sizes: SampleSizeOptions
    optimizer: FitOptimizerOptions
    cache: str
    epochs: int


def load_fit_config(path: str | Path) -> FitConfig:
    """Load one bound-head fitting recipe."""
    config = load_typed_config(path, FitConfig, defaults=FIT_DEFAULTS)
    _validate_head_spec(config.head_spec)
    return config


def _validate_head_spec(value: str) -> None:
    from geodive.bounds.registry import HEAD_GROUPS, HEAD_SPECS

    if value in HEAD_GROUPS or value in HEAD_SPECS:
        return
    choices = ", ".join((*HEAD_GROUPS, *HEAD_SPECS))
    raise ConfigError(f"head_spec: expected one of {choices}, got {value!r}")


__all__ = [
    "FitConfig",
    "FitLossOptions",
    "FitOptimizerOptions",
    "FoldOptions",
    "SampleSizeOptions",
    "load_fit_config",
]

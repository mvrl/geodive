"""Define and load typed bound-head fitting configurations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from geodive.config import ScriptConfig, load_typed_config
FIT_DEFAULTS = {
    "folds": {"k": 3, "seeds": [0, 1, 2], "val_frac": 0.2, "strict_nodes": True},
    "loss": {"kind": "default", "quantile": 0.99},
    "sample_sizes": {"positives": 2048, "descendants": 24},
    "optimizer": {"learning_rate": 0.001},
    "cache": "results:caches/image",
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
    return load_typed_config(path, FitConfig, defaults=FIT_DEFAULTS)


__all__ = [
    "FitConfig", "FitLossOptions", "FitOptimizerOptions", "FoldOptions", "SampleSizeOptions",
    "load_fit_config",
]

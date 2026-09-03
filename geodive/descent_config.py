"""Define and load typed descent configurations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from geodive.config import ScriptConfig, load_typed_config
from geodive.fit_config import FoldOptions

DESCENT_DEFAULTS = {
    "stop_k": 1,
    "target_reach": 95.0,
    "cap_frac": 0.6,
    "k_values": [1, 5, 10],
    "n_boot": 1000,
    "folds": {"k": 3, "seeds": [0, 1, 2], "val_frac": 0.2, "strict_nodes": True},
    "fit": {
        "epochs": 400, "learning_rate": 0.001, "batch_pairs": 2048,
        "max_descendants": 24, "quantile": 0.99, "seed_mode": "labeled",
    },
    "cache": "results:caches/image",
    "head_bundle": "",
}


@dataclass(frozen=True)
class DescentFitOptions:
    """Configure the shared bound-head fit loop."""

    epochs: int
    learning_rate: float
    batch_pairs: int
    max_descendants: int
    quantile: float
    seed_mode: str


@dataclass(frozen=True, kw_only=True)
class DescentConfig(ScriptConfig):
    """Configure fixed-budget or adaptive descent."""

    preset: str
    mode: str
    arms: tuple[str, ...]
    budget_pcts: tuple[float, ...]
    tau_grid: tuple[float, ...]
    tau_source: str
    stop_k: int
    target_reach: float
    cap_frac: float
    k_values: tuple[int, ...]
    n_boot: int
    baseline_arm: str
    folds: FoldOptions
    fit: DescentFitOptions
    cache: str
    head_bundle: str
    record_mode: str


def _error(message: str) -> ValueError:
    from geodive.config import ConfigError

    return ConfigError(message)


def validate_descent_config(config: Any) -> None:
    """Validate descent-only combinations without loading data or models."""
    if config.mode not in {"fixed", "adaptive"}:
        raise _error(f"mode: expected fixed or adaptive, got {config.mode}")
    if not config.arms or len(set(config.arms)) != len(config.arms):
        raise _error(f"arms: expected unique non-empty names, got {list(config.arms)}")
    if config.baseline_arm not in config.arms:
        raise _error(f"baseline_arm: expected configured arm, got {config.baseline_arm!r}")
    if config.record_mode not in {"scalar", "visited_csr"}:
        raise _error(f"record_mode: expected scalar or visited_csr, got {config.record_mode}")
    if config.mode == "fixed" and not config.budget_pcts:
        raise _error("budget_pcts: expected non-empty fixed grid, got empty")
    if config.mode == "adaptive" and not config.tau_grid:
        if not config.tau_source:
            raise _error("tau_grid: expected non-empty adaptive grid or tau source, got neither")
    if not 0.0 <= config.target_reach <= 100.0:
        raise _error(f"target_reach: expected value in [0, 100], got {config.target_reach}")
    if not 0.0 < config.cap_frac <= 1.0:
        raise _error(f"cap_frac: expected value in (0, 1], got {config.cap_frac}")
    if config.stop_k <= 0 or any(value <= 0 for value in config.k_values):
        raise _error(f"rank cutoffs: expected positive values, got {config.stop_k} and {config.k_values}")
    if config.n_boot <= 0:
        raise _error(f"n_boot: expected positive integer, got {config.n_boot}")
    if config.fit.seed_mode not in {"labeled", "base"}:
        raise _error(
            f"fit.seed_mode: expected labeled or base, got {config.fit.seed_mode}"
        )
    if config.fit.seed_mode == "base" and tuple(config.arms) != ("tdm",):
        raise _error(f"arms: expected tdm-only base seed mode, got {list(config.arms)}")


def load_descent_config(path: str | Path) -> DescentConfig:
    """Load and validate one descent experiment."""
    config = load_typed_config(path, DescentConfig, defaults=DESCENT_DEFAULTS)
    validate_descent_config(config)
    return config


__all__ = [
    "DescentConfig", "DescentFitOptions", "load_descent_config",
    "validate_descent_config",
]

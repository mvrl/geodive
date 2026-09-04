"""Typed recipes for hierarchical descent."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from geodive.config import ConfigError, ScriptConfig, load_typed_config
from geodive.bounds.config import FoldOptions

DESCENT_DEFAULTS = {
    "k_values": [1, 5, 10],
    "n_boot": 1000,
    "bootstrap_seed": 0,
    "tau_grid": [],
    "tau_source": "",
    "stop_k": 1,
    "target_reach": 95.0,
    "cap_frac": 0.6,
    "query_limit": None,
    "folds": {"k": 3, "seeds": [0, 1, 2], "strict_nodes": True},
    "fit": {
        "epochs": 400, "batch_pairs": 2048,
        "max_descendants": 24, "seed_mode": "labeled",
    },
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
    policies: tuple[str, ...]
    budget_pcts: tuple[float, ...]
    tau_grid: tuple[float, ...]
    tau_source: str
    stop_k: int
    target_reach: float
    cap_frac: float
    k_values: tuple[int, ...]
    n_boot: int
    bootstrap_seed: int
    baseline_policy: str
    folds: FoldOptions
    fit: DescentFitOptions
    cache: str
    head_bundle: str
    record_mode: str
    query_limit: int | None


def _validate_query_limit(value: Any) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
    ):
        raise ConfigError(
            f"query_limit: expected positive integer or null, got {value}"
        )


def _validate_descent_mapping(values: dict[str, Any]) -> dict[str, Any]:
    _validate_query_limit(values["query_limit"])
    return values


def validate_descent_config(config: Any) -> None:
    """Validate descent-only combinations without loading data or models."""
    _validate_query_limit(config.query_limit)
    if config.mode not in {"fixed", "adaptive"}:
        raise ConfigError(f"mode: expected fixed or adaptive, got {config.mode}")
    if not config.policies or len(set(config.policies)) != len(config.policies):
        raise ConfigError(
            f"policies: expected unique non-empty names, got {list(config.policies)}"
        )
    if config.baseline_policy not in config.policies:
        raise ConfigError(
            f"baseline_policy: expected configured policy, got {config.baseline_policy!r}"
        )
    if config.record_mode not in {"scalar", "visited_csr"}:
        raise ConfigError(f"record_mode: expected scalar or visited_csr, got {config.record_mode}")
    if config.mode == "fixed" and not config.budget_pcts:
        raise ConfigError("budget_pcts: expected non-empty fixed grid, got empty")
    if config.mode == "adaptive" and not config.tau_grid:
        if not config.tau_source:
            raise ConfigError("tau_grid: expected non-empty adaptive grid or tau source, got neither")
    if not 0.0 <= config.target_reach <= 100.0:
        raise ConfigError(f"target_reach: expected value in [0, 100], got {config.target_reach}")
    if not 0.0 < config.cap_frac <= 1.0:
        raise ConfigError(f"cap_frac: expected value in (0, 1], got {config.cap_frac}")
    if config.stop_k <= 0 or any(value <= 0 for value in config.k_values):
        raise ConfigError(f"rank cutoffs: expected positive values, got {config.stop_k} and {config.k_values}")
    if config.n_boot <= 0:
        raise ConfigError(f"n_boot: expected positive integer, got {config.n_boot}")
    if config.bootstrap_seed < 0:
        raise ConfigError(
            f"bootstrap_seed: expected non-negative integer, got {config.bootstrap_seed}"
        )
    if config.fit.seed_mode not in {"labeled", "base"}:
        raise ConfigError(
            f"fit.seed_mode: expected labeled or base, got {config.fit.seed_mode}"
        )
    if config.fit.seed_mode == "base" and tuple(config.policies) != ("tdm",):
        raise ConfigError(
            f"policies: expected tdm-only base seed mode, got {list(config.policies)}"
        )


def load_descent_config(path: str | Path) -> DescentConfig:
    """Load and validate one descent experiment."""
    config = load_typed_config(
        path, DescentConfig, defaults=DESCENT_DEFAULTS,
        transform=_validate_descent_mapping,
    )
    validate_descent_config(config)
    return config


__all__ = [
    "DescentConfig", "DescentFitOptions", "load_descent_config",
    "validate_descent_config",
]

"""Define descent fit options and resolve named descent presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DescentFitOptions:
    """Configure the shared bound-head fit loop."""

    epochs: int
    learning_rate: float
    batch_pairs: int
    max_descendants: int
    quantile: float
    seed_mode: str


def _error(message: str) -> ValueError:
    from geodive.config import ConfigError

    return ConfigError(message)


def resolve_descent_preset(raw: dict[str, Any]) -> dict[str, Any]:
    """Replace the descent preset catalog with its selected complete block."""
    if raw.get("stage") != "descent" or "presets" not in raw:
        return raw
    presets = raw.get("presets")
    selected = raw.get("preset")
    if not isinstance(presets, dict):
        raise _error(f"presets: expected mapping, got {type(presets).__name__}")
    if selected not in presets:
        raise _error(f"preset: expected one of {sorted(presets)}, got {selected}")
    defaults = raw.get("defaults", {})
    if not isinstance(defaults, dict):
        raise _error(f"defaults: expected mapping, got {type(defaults).__name__}")
    block = presets[selected]
    if not isinstance(block, dict):
        raise _error(f"presets.{selected}: expected mapping, got {type(block).__name__}")
    result = {key: value for key, value in raw.items() if key not in {"defaults", "presets"}}
    overlap = sorted(set(result).intersection(defaults))
    if overlap:
        raise _error(f"defaults: expected unique resolved keys, got {overlap}")
    result.update(defaults)
    result.update(block)
    return result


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


__all__ = ["DescentFitOptions", "resolve_descent_preset", "validate_descent_config"]

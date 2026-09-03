"""Define the qualitative-stage configuration outside the central schema module."""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

from geodive.config import ConfigError, ScriptConfig, load_typed_config


@dataclass(frozen=True)
class QualitativeInputs:
    """Locate mining records and export sources relative to the result root."""

    records: str
    cache_metadata: str
    elite: str
    winners: str
    traversals: str
    tiles: tuple[str, ...]
    cases: str


@dataclass(frozen=True, kw_only=True)
class QualitativeConfig(ScriptConfig):
    """Configure deterministic case mining or image export."""

    mode: str
    case_ids: tuple[int, ...]
    caps: tuple[int, ...]
    arm: str
    seed: int
    limit: int
    min_tiles: int
    min_pruned_size: int
    inputs: QualitativeInputs

    def __post_init__(self) -> None:
        validate_qualitative_config(self)


def validate_qualitative_config(config: QualitativeConfig) -> None:
    """Reject unsupported modes and invalid mining limits."""
    if config.mode not in {"mine", "export"}:
        raise ConfigError(f"mode: expected mine or export, got {config.mode}")
    if any(value <= 0 for value in config.caps):
        raise ConfigError(f"caps: expected positive integers, got {list(config.caps)}")
    if config.limit <= 0:
        raise ConfigError(f"limit: expected positive integer, got {config.limit}")
    if config.min_tiles <= 0:
        raise ConfigError(f"min_tiles: expected positive integer, got {config.min_tiles}")
    if config.min_pruned_size < 0:
        raise ConfigError(f"min_pruned_size: expected non-negative integer, got {config.min_pruned_size}")


def load_qualitative_config(path: str | Path) -> QualitativeConfig:
    """Load one qualitative-case recipe."""
    return load_typed_config(path, QualitativeConfig)


__all__ = [
    "QualitativeConfig", "QualitativeInputs", "load_qualitative_config",
    "validate_qualitative_config",
]

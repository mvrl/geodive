"""Typed recipe for qualitative case export."""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

from geodive.config import ConfigError, ScriptConfig, load_typed_config


@dataclass(frozen=True)
class QualitativeInputs:
    """Locate winner, elite, and tile sources below results and the reviewed case manifest below the repository."""

    elite: str
    winners: str
    tiles: tuple[str, ...]
    cases: str


@dataclass(frozen=True, kw_only=True)
class QualitativeConfig(ScriptConfig):
    """Configure deterministic qualitative image export."""

    case_ids: tuple[int, ...]
    inputs: QualitativeInputs

    def __post_init__(self) -> None:
        validate_qualitative_config(self)


def validate_qualitative_config(config: QualitativeConfig) -> None:
    """Reject duplicate case selections."""
    if len(config.case_ids) != len(set(config.case_ids)):
        raise ConfigError(f"case_ids: expected unique ids, got {list(config.case_ids)}")


def load_qualitative_config(path: str | Path) -> QualitativeConfig:
    """Load one qualitative-case recipe."""
    return load_typed_config(path, QualitativeConfig)


__all__ = [
    "QualitativeConfig",
    "QualitativeInputs",
    "load_qualitative_config",
    "validate_qualitative_config",
]

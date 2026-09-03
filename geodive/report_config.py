"""Define and load typed publication and verification configurations."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from geodive.config import ConfigError, ScriptConfig, load_mapping, load_typed_config

VERIFY_CHECKS = (
    "identities", "checkpoint", "cache", "determinism", "traversal", "records",
    "full_budget_closure", "endpoints", "rerank", "cells", "tables", "figures",
    "camera_ready_flags", "repository",
)


@dataclass(frozen=True)
class ReportCostOptions:
    """Configure report-only cost conversions."""

    forward_ms_per_tile: float
    gflops_per_tile: float
    cascade_latency_ratio: float
    cascade_flops_ratio: float
    cascade_shortlist: int


@dataclass(frozen=True)
class VerifyTolerances:
    """Configure verification tolerances."""

    floating_absolute: float
    layout_fraction: float


@dataclass(frozen=True, kw_only=True)
class ReportConfig(ScriptConfig):
    """Configure publication table and manifest assembly."""

    profile: str
    bundle_inputs: Mapping[str, str]
    emitters: tuple[str, ...]
    inline_ledgers: tuple[str, ...]
    reference_tables: str
    manifest: str
    provenance: str
    publish_policy: str
    costs: ReportCostOptions


@dataclass(frozen=True, kw_only=True)
class VerifyConfig(ScriptConfig):
    """Configure publication-bundle verification."""

    profile: str
    report_config: str
    references: Mapping[str, str]
    tolerances: VerifyTolerances
    required_checks: tuple[str, ...]


def _validate_report(config: ReportConfig) -> None:
    if config.profile not in {"submitted", "camera_ready"}:
        raise ConfigError(f"profile: expected submitted or camera_ready, got {config.profile}")
    if config.publish_policy not in {"replace", "validate"}:
        raise ConfigError(f"publish_policy: expected replace or validate, got {config.publish_policy}")
    if any(value <= 0 for value in dataclasses.astuple(config.costs)):
        raise ConfigError(f"costs: expected positive values, got {list(dataclasses.astuple(config.costs))}")


def load_report_config(path: str | Path) -> ScriptConfig:
    """Load an image or text publication recipe."""
    raw = load_mapping(path)
    if raw.get("mode") == "rlp_text":
        from geodive.text_config import TextReportConfig, validate_text_config

        config = load_typed_config(path, TextReportConfig)
        validate_text_config(config)
        return config
    config = load_typed_config(path, ReportConfig)
    _validate_report(config)
    return config


def load_verify_config(path: str | Path) -> VerifyConfig:
    """Load one publication verification recipe."""
    config = load_typed_config(path, VerifyConfig)
    if config.profile not in {"submitted", "camera_ready"}:
        raise ConfigError(f"profile: expected submitted or camera_ready, got {config.profile}")
    if config.required_checks != VERIFY_CHECKS:
        raise ConfigError(
            f"required_checks: expected {list(VERIFY_CHECKS)}, got {list(config.required_checks)}"
        )
    return config


__all__ = [
    "ReportConfig", "ReportCostOptions", "VerifyConfig", "VerifyTolerances",
    "load_report_config", "load_verify_config",
]

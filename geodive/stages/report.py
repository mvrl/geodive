"""Dispatch the report stage."""

from __future__ import annotations

import argparse

from geodive.config import ReportConfig
from geodive.stages import validate_or_raise
from geodive.text_config import TextReportConfig


def _execute(config, mode: str) -> None:
    if isinstance(config, TextReportConfig):
        from geodive.reports.text import aggregate_rlp_text
        aggregate_rlp_text(config, mode)
        return
    if not isinstance(config, ReportConfig):
        raise NotImplementedError(f"report config: expected report schema, got {type(config).__name__}")
    from geodive.reports.aggregates import build_inputs
    from geodive.reports.provenance import build_provenance
    from geodive.reports.publish import build_ledgers, build_manifest
    from geodive.reports.tables import emit_tables
    selected = _publish_mode(config, mode)
    build_inputs(config, selected)
    emit_tables(config, selected)
    build_ledgers(config, selected)
    build_provenance(config, selected)
    build_manifest(config, selected)


def _publish_mode(config: ReportConfig, mode: str) -> str:
    if mode != "error":
        return mode
    if config.publish_policy == "replace":
        return "replace"
    if config.publish_policy == "validate":
        return "resume"
    raise ValueError(f"publish_policy: expected replace or validate, got {config.publish_policy}")


def run(args: argparse.Namespace) -> int:
    """Validate configuration before stage execution."""
    return validate_or_raise("report", args, _execute)

"""Dispatch the report stage."""

from __future__ import annotations

import argparse

from geodive.stages import validate_or_raise
from geodive.text_config import TextReportConfig


def _execute(config, mode: str) -> None:
    if not isinstance(config, TextReportConfig):
        raise NotImplementedError(f"report config: expected text aggregation, got {type(config).__name__}")
    from geodive.reports.text import aggregate_rlp_text
    aggregate_rlp_text(config, mode)


def run(args: argparse.Namespace) -> int:
    """Validate configuration before stage execution."""
    return validate_or_raise("report", args, _execute)

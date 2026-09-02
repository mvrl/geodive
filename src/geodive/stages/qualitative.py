"""Dispatch the qualitative stage."""

from __future__ import annotations

import argparse

from geodive.stages import validate_or_raise


def run(args: argparse.Namespace) -> int:
    """Validate configuration before stage execution."""
    return validate_or_raise("qualitative", args)

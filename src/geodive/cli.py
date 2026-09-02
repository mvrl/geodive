"""Expose the twelve configuration-driven pipeline stages."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from geodive.stages import STAGE_RUNNERS


STAGES = tuple(STAGE_RUNNERS)


def _add_stage_parser(subparsers: argparse._SubParsersAction, stage: str) -> None:
    parser = subparsers.add_parser(stage, help=f"Run the {stage} stage.")
    parser.add_argument("--config", required=True, help="Path to the stage YAML.")
    parser.add_argument("--output", help="Override the configured output path.")
    parser.add_argument("--seed", type=int, help="Override the run seed.")
    parser.add_argument("--device", help="Override the compute device.")
    parser.add_argument("--workers", type=int, help="Override the worker count.")
    parser.add_argument("--preset", help="Select a named configuration preset.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the resolved plan.")
    parser.add_argument("--resume", action="store_true", help="Resume from a valid existing artifact.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing artifact.")
    parser.set_defaults(stage=stage)


def build_parser() -> argparse.ArgumentParser:
    """Build the public command parser."""
    parser = argparse.ArgumentParser(prog="geodive", description="Run a GeoDIVE pipeline stage.")
    subparsers = parser.add_subparsers(dest="stage", required=True)
    for stage in STAGES:
        _add_stage_parser(subparsers, stage)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse one stage command and dispatch it."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume and args.overwrite:
        parser.error("mode: expected at most one of --resume or --overwrite, got both")
    return STAGE_RUNNERS[args.stage](args)

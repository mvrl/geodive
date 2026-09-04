"""Parse the shared command-line arguments for pipeline entry points."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from typing import Any, Mapping

from geodive.config import ScriptConfig, config_to_dict, override_config

Loader = Callable[[str], ScriptConfig]
Executor = Callable[[ScriptConfig, str], Any]
DryRunDetails = Callable[[ScriptConfig], Mapping[str, Any]]


def _parser(description: str, *, device: bool, seed: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to one YAML configuration.")
    if device:
        parser.add_argument("--device", help="Override the configured compute device.")
    if seed:
        parser.add_argument(
            "--seed",
            type=int,
            help="Override run_seed and configured seed, sampling_seed, and subset_seed fields.",
        )
    parser.add_argument("--output", help="Override the configured output path.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved plan.")
    return parser


def run_script(
    loader: Loader,
    executor: Executor,
    argv: Sequence[str] | None = None,
    *,
    name: str,
    description: str,
    device: bool = False,
    seed: bool = False,
    dry_run_details: DryRunDetails | None = None,
) -> int:
    """Resolve one config, print a dry run, or call its library runner."""
    args = _parser(description, device=device, seed=seed).parse_args(argv)
    values = {
        "output": args.output,
        "device": getattr(args, "device", None),
        "run_seed": getattr(args, "seed", None),
    }
    config = override_config(loader(args.config), values)
    mode = "replace" if args.overwrite else "error"
    if args.dry_run:
        printed_config = config_to_dict(config)
        parameters = printed_config.get("parameters", {})
        if "api_key" in parameters:
            parameters["api_key"] = "<redacted>"
        plan = {
            "script": name,
            "existing_output": "replace" if args.overwrite else "fail",
            "config": printed_config,
        }
        if dry_run_details is not None:
            details = dict(dry_run_details(config))
            if details:
                plan["resolved_protocol"] = details
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    executor(config, mode)
    return 0

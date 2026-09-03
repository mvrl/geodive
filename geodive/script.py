"""Provide the small shared contract used by executable scripts."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from geodive.config import StageConfig, apply_overrides, config_to_dict, load_stage_config

Executor = Callable[[StageConfig, str], Any]


def _parser(description: str, *, device: bool, seed: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to one YAML configuration.")
    if device:
        parser.add_argument("--device", help="Override the configured compute device.")
    if seed:
        parser.add_argument("--seed", type=int, help="Override the configured run seed.")
    parser.add_argument("--output", help="Override the configured output path.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved plan.")
    return parser


def _selected_stage(path: Path, executors: Mapping[str, Executor]) -> str:
    if len(executors) == 1:
        return next(iter(executors))
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"config: expected readable YAML, got {path}") from exc
    stage = raw.get("stage") if isinstance(raw, dict) else None
    if stage not in executors:
        raise ValueError(f"stage: expected one of {sorted(executors)}, got {stage!r}")
    return str(stage)


def run_script(
    executors: Mapping[str, Executor],
    argv: Sequence[str] | None = None,
    *,
    description: str,
    device: bool = False,
    seed: bool = False,
) -> int:
    """Resolve one config, print a dry run, or call its library runner."""
    args = _parser(description, device=device, seed=seed).parse_args(argv)
    path = Path(args.config)
    stage = _selected_stage(path, executors)
    overrides = {
        "output": args.output,
        "device": getattr(args, "device", None),
        "seed": getattr(args, "seed", None),
    }
    config = apply_overrides(load_stage_config(path, stage), overrides)
    mode = "replace" if args.overwrite else "error"
    if args.dry_run:
        plan = {"stage": stage, "mode": mode, "config": config_to_dict(config)}
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    executors[stage](config, mode)
    return 0

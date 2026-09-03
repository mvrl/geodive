"""Register thin dispatchers for every pipeline stage."""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable
from typing import Any

from geodive.config import StageConfig, apply_overrides, config_to_dict, load_stage_config


def validate_or_raise(
    stage: str,
    args: argparse.Namespace,
    executor: Callable[[StageConfig, str], Any],
) -> int:
    """Validate a stage config, print dry runs, or invoke its executor."""
    overrides = {
        "output": args.output,
        "seed": args.seed,
        "device": args.device,
        "workers": args.workers,
    }
    config = apply_overrides(load_stage_config(args.config, stage, args.preset), overrides)
    mode = "resume" if args.resume else "replace" if args.overwrite else "error"
    plan = {"stage": stage, "mode": mode, "config": config_to_dict(config)}
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    executor(config, mode)
    return 0


def _lazy_runner(stage: str) -> Callable[[argparse.Namespace], int]:
    """Import one stage implementation only when its command is invoked."""
    module_name = stage.replace("-", "_")

    def run(args: argparse.Namespace) -> int:
        module = importlib.import_module(f"geodive.stages.{module_name}")
        return int(module.run(args))

    return run


STAGE_RUNNERS: dict[str, Callable[[argparse.Namespace], int]] = {
    stage: _lazy_runner(stage) for stage in (
        "data", "train", "export-checkpoint", "cache", "fit", "descent",
        "rerank", "compare", "qualitative", "report", "figures", "verify",
    )
}

"""Register thin dispatchers for every pipeline stage."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from typing import Any

from geodive.config import StageConfig, apply_overrides, config_to_dict, load_stage_config


def validate_or_raise(
    stage: str,
    args: argparse.Namespace,
    executor: Callable[[StageConfig, str], Any] | None = None,
) -> int:
    """Validate a stage config, print dry runs, or invoke its executor."""
    overrides = {
        "output": args.output,
        "seed": args.seed,
        "device": args.device,
        "workers": args.workers,
    }
    config = apply_overrides(
        load_stage_config(args.config, stage, preset=getattr(args, "preset", None)), overrides,
    )
    mode = "resume" if args.resume else "replace" if args.overwrite else "error"
    plan = {"stage": stage, "mode": mode, "config": config_to_dict(config)}
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if executor is None:
        raise NotImplementedError(f"stage: expected implemented executor, got {stage!r}")
    executor(config, mode)
    return 0


from geodive.stages import cache as cache_stage
from geodive.stages import compare as compare_stage
from geodive.stages import data as data_stage
from geodive.stages import descent as descent_stage
from geodive.stages import export_checkpoint as export_checkpoint_stage
from geodive.stages import figures as figures_stage
from geodive.stages import fit as fit_stage
from geodive.stages import qualitative as qualitative_stage
from geodive.stages import report as report_stage
from geodive.stages import rerank as rerank_stage
from geodive.stages import train as train_stage
from geodive.stages import verify as verify_stage


STAGE_RUNNERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "data": data_stage.run,
    "train": train_stage.run,
    "export-checkpoint": export_checkpoint_stage.run,
    "cache": cache_stage.run,
    "fit": fit_stage.run,
    "descent": descent_stage.run,
    "rerank": rerank_stage.run,
    "compare": compare_stage.run,
    "qualitative": qualitative_stage.run,
    "report": report_stage.run,
    "figures": figures_stage.run,
    "verify": verify_stage.run,
}

"""Dispatch the export-checkpoint stage."""

from __future__ import annotations

import argparse

from geodive.adapter.checkpoint import export_checkpoint
from geodive.config import ExportCheckpointConfig, StageConfig
from geodive.stages import validate_or_raise


def _execute(config: StageConfig, mode: str) -> None:
    if not isinstance(config, ExportCheckpointConfig):
        raise ValueError(f"config: expected ExportCheckpointConfig, got {type(config).__name__}")
    artifact = export_checkpoint(
        config.input,
        config.output,
        source_key_mapping=config.source_key_mapping,
        adapter_names=config.adapter_names,
        mode=mode,
    )
    print(artifact.path)


def run(args: argparse.Namespace) -> int:
    """Validate configuration and export one checkpoint."""
    return validate_or_raise("export-checkpoint", args, _execute)

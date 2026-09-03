"""Export slim adapter checkpoints from validated configuration."""

from __future__ import annotations

from geodive.adapter.checkpoint import export_checkpoint
from geodive.config import ExportCheckpointConfig, StageConfig


def execute(config: StageConfig, mode: str) -> None:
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

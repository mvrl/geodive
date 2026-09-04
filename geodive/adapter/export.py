"""Export slim adapter checkpoints from validated configuration."""

from __future__ import annotations

from geodive.adapter.checkpoint import export_checkpoint
from geodive.adapter.config import ExportCheckpointConfig


def execute(config: ExportCheckpointConfig, mode: str) -> None:
    artifact = export_checkpoint(
        config.input,
        config.output,
        source_key_mapping=config.source_key_mapping,
        adapter_names=config.adapter_names,
        mode=mode,
    )
    print(artifact.path)

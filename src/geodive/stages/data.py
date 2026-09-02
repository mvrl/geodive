"""Dispatch the data stage."""

from __future__ import annotations

import argparse
from pathlib import Path

from geodive.config import DataConfig
from geodive.io import atomic_write, sha256_file
from geodive.stages import validate_or_raise


def _execute(config: DataConfig, mode: str) -> None:
    if config.mode != "validate":
        raise ValueError(f"mode: expected validate, got {config.mode!r}")
    metadata = Path(config.datasets.instance_metadata)
    if not metadata.is_file():
        raise ValueError(f"datasets.instance_metadata: expected file, got {metadata}")
    try:
        relative_metadata = metadata.relative_to(config.paths.data_root)
    except ValueError as exc:
        raise ValueError(
            f"datasets.instance_metadata: expected path under data_root, got {metadata}"
        ) from exc
    payload = {
        "schema_version": 1,
        "run_id": config.run.id,
        "dataset": {
            "git10m": {"id": config.datasets.git10m_id, "revision": config.datasets.git10m_revision},
            "dense20k": {"id": config.datasets.dense20k_id, "revision": config.datasets.dense20k_revision},
        },
        "artifacts": {
            "instance_metadata": {
                "path": str(relative_metadata),
                "bytes": metadata.stat().st_size,
                "sha256": sha256_file(metadata),
            }
        },
        "status": "validated",
    }
    atomic_write(config.output, payload, kind="json", mode=mode)


def run(args: argparse.Namespace) -> int:
    """Validate data inputs and write their manifest."""
    return validate_or_raise("data", args, _execute)

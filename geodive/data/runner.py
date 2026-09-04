"""Validate local instance metadata and manifest declared dataset references."""

from __future__ import annotations

from pathlib import Path

from geodive.cache.config import DataConfig
from geodive.data.instances import read_instance_metadata
from geodive.io import atomic_write, roots, sha256_file

_COMMIT_LENGTH = 40


def _validate_revision(field: str, value: str | None) -> None:
    """Accept an immutable 40-character commit or an explicit null."""
    if value is None:
        return
    if len(value) != _COMMIT_LENGTH or set(value) - set("0123456789abcdef"):
        raise ValueError(
            f"{field}: expected a 40-character lowercase hexadecimal commit or null, "
            f"got {value!r}"
        )


def execute(config: DataConfig, mode: str) -> None:
    if config.mode != "validate":
        raise ValueError(f"mode: expected validate, got {config.mode!r}")
    references = {
        "datasets.git10m_id": config.datasets.git10m_id,
        "datasets.dense20k_id": config.datasets.dense20k_id,
    }
    for field, value in references.items():
        if not value.strip():
            raise ValueError(f"{field}: expected non-empty string, got {value!r}")
    _validate_revision("datasets.git10m_revision", config.datasets.git10m_revision)
    _validate_revision("datasets.dense20k_revision", config.datasets.dense20k_revision)
    metadata = Path(config.datasets.instance_metadata)
    if not metadata.is_file():
        raise ValueError(f"datasets.instance_metadata: expected file, got {metadata}")
    try:
        relative_metadata = metadata.relative_to(roots().data)
    except ValueError as exc:
        raise ValueError(
            f"datasets.instance_metadata: expected path under data_root, got {metadata}"
        ) from exc
    read_instance_metadata(metadata)
    payload = {
        "schema_version": 1,
        "run_id": config.run_id,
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
        "status": "instance_metadata_validated",
    }
    atomic_write(config.output, payload, kind="json", mode=mode)

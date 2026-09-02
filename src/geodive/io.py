"""Write, hash, and validate artifacts through one atomic interface."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

WRITE_MODES = {"error", "replace", "resume"}
ARTIFACT_KINDS = {"bytes", "json", "npz", "parquet", "text", "torch"}


@dataclass(frozen=True)
class ArtifactInfo:
    """Describe a validated artifact."""

    path: Path
    sha256: str
    bytes: int
    kind: str
    written: bool


def sha256_file(path: str | Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_contents(path: Path, kind: str) -> None:
    if kind == "json":
        with path.open("r", encoding="utf-8") as handle:
            json.load(handle)
    elif kind == "npz":
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                np.asarray(archive[key])
    elif kind == "torch":
        torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    elif kind == "parquet":
        import pyarrow.parquet as parquet

        parquet.ParquetFile(path).metadata
    elif kind == "bytes":
        with path.open("rb") as handle:
            handle.read(1)
    else:
        path.read_text(encoding="utf-8")


def validate_artifact(
    path: str | Path,
    kind: str,
    *,
    expected_sha256: str | None = None,
    written: bool = False,
) -> ArtifactInfo:
    """Validate an artifact's existence, contents, and optional digest."""
    target = Path(path)
    if kind not in ARTIFACT_KINDS:
        raise ValueError(f"kind: expected supported artifact kind, got {kind}")
    if not target.is_file():
        raise ValueError(f"path: expected artifact file, got {target}")
    if target.stat().st_size == 0:
        raise ValueError(f"path: expected non-empty artifact, got {target}")
    try:
        _validate_contents(target, kind)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"path: expected valid {kind} artifact, got {target}") from exc
    digest = sha256_file(target)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"sha256: expected {expected_sha256}, got {digest}")
    return ArtifactInfo(target, digest, target.stat().st_size, kind, written)


def _write_payload(handle: Any, kind: str, payload: Any) -> None:
    if kind == "json":
        text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        handle.write(text.encode("utf-8"))
    elif kind == "npz":
        if not isinstance(payload, Mapping):
            raise ValueError(f"payload: expected mapping for npz, got {type(payload).__name__}")
        np.savez_compressed(handle, **payload)
    elif kind == "torch":
        torch.save(payload, handle)
    elif kind == "parquet":
        payload.to_parquet(handle, index=False)
    elif kind == "bytes":
        if not isinstance(payload, (bytes, bytearray)):
            raise ValueError(f"payload: expected bytes, got {type(payload).__name__}")
        handle.write(payload)
    elif isinstance(payload, str):
        handle.write(payload.encode("utf-8"))
    else:
        raise ValueError(f"payload: expected string for text, got {type(payload).__name__}")


def atomic_write(
    path: str | Path,
    payload: Any,
    *,
    kind: str,
    mode: str = "error",
) -> ArtifactInfo:
    """Atomically write a supported artifact with one overwrite policy."""
    target = Path(path)
    if mode not in WRITE_MODES:
        raise ValueError(f"mode: expected error, replace, or resume, got {mode}")
    if kind not in ARTIFACT_KINDS:
        raise ValueError(f"kind: expected supported artifact kind, got {kind}")
    if target.exists() and mode == "error":
        raise FileExistsError(f"path: expected absent for mode error, got {target}")
    if target.exists() and mode == "resume":
        return validate_artifact(target, kind)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w+b", dir=target.parent, prefix=f".{target.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            _write_payload(handle, kind, payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    return validate_artifact(target, kind, written=True)

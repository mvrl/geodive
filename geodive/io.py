"""Write, hash, and validate artifacts through one atomic interface."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

WRITE_MODES = {"error", "replace", "resume"}
ARTIFACT_KINDS = {"bytes", "json", "npz", "parquet", "text", "torch"}
TORCH_NUMPY_DTYPES = (
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
)


@dataclass(frozen=True)
class DeploymentRoots:
    """Hold the three environment-defined deployment roots."""

    data: Path
    checkpoints: Path
    results: Path


def roots() -> DeploymentRoots:
    """Resolve deployment roots from the process environment."""
    value = os.environ.get("GEODIVE_DATA_ROOT", "").strip()
    if not value:
        raise ValueError("GEODIVE_DATA_ROOT: expected non-empty path, got unset")
    data = Path(value)
    checkpoints = Path(os.environ.get("GEODIVE_CKPT_ROOT") or data / "checkpoints")
    results = Path(os.environ.get("GEODIVE_RESULTS_ROOT") or data / "results")
    return DeploymentRoots(data, checkpoints, results)


@dataclass(frozen=True)
class ArtifactInfo:
    """Describe a validated artifact."""

    path: Path
    sha256: str
    bytes: int
    kind: str
    written: bool


def _torch_safe_globals() -> list[Any]:
    from numpy.core.multiarray import _reconstruct

    dtype_types = {type(np.dtype(name)) for name in TORCH_NUMPY_DTYPES}
    return [_reconstruct, np.ndarray, np.dtype, *sorted(dtype_types, key=str)]


def _load_torch(source: Any, *, mmap: bool) -> Any:
    import torch

    with torch.serialization.safe_globals(_torch_safe_globals()):
        return torch.load(source, map_location="cpu", mmap=mmap, weights_only=True)


def load_torch_artifact(path: str | Path) -> Any:
    """Load tensor and plain-data artifacts without executing arbitrary globals."""
    return _load_torch(Path(path), mmap=True)


def preflight_torch_artifact() -> None:
    """Check safe NumPy-in-Torch serialization before expensive computation."""
    import torch

    buffer = io.BytesIO()
    arrays = {name: np.zeros(1, dtype=np.dtype(name)) for name in TORCH_NUMPY_DTYPES}
    torch.save({"arrays": arrays}, buffer)
    buffer.seek(0)
    try:
        _load_torch(buffer, mmap=False)
    except Exception as exc:
        raise ValueError(
            "torch serialization: expected safe numpy round trip, got runtime serialization failure"
        ) from exc


def artifact_sibling(summary: str | Path, suffix: str) -> Path:
    """Append an artifact suffix after an optional JSON summary extension."""
    path = Path(summary)
    stem = str(path)[: -len(path.suffix)] if path.suffix == ".json" else str(path)
    if not suffix.startswith("."):
        raise ValueError(f"suffix: expected leading dot, got {suffix!r}")
    return Path(stem + suffix)


def check_output_paths(paths: Sequence[str | Path], mode: str) -> None:
    """Reject occupied output paths before computation when mode is error."""
    if mode == "error":
        for path in paths:
            if Path(path).exists():
                raise FileExistsError(f"output: expected absent for mode error, got {path}")


def portable_path(path: str | Path, roots: Mapping[str, str | Path]) -> str:
    """Encode an artifact path relative to one declared deployment root."""
    source = Path(os.path.normpath(os.path.abspath(path)))
    for name in ("results", "data", "repo"):
        if name not in roots:
            continue
        root = Path(os.path.normpath(os.path.abspath(roots[name])))
        for candidate in (source, Path(path).resolve()):
            for base in (root, Path(roots[name]).resolve()):
                try:
                    relative = candidate.relative_to(base)
                except ValueError:
                    continue
                return f"{name}:{relative.as_posix()}"
    raise ValueError(f"path: expected location under a declared root, got {Path(path).resolve()}")


def resolve_portable_path(value: str, roots: Mapping[str, str | Path]) -> Path:
    """Resolve one root-qualified artifact path."""
    name, separator, relative = str(value).partition(":")
    if separator and name in roots:
        if not relative or Path(relative).is_absolute():
            raise ValueError(f"path: expected relative {name} path, got {relative!r}")
        root = Path(roots[name])
        target = root / relative
        try:
            Path(os.path.normpath(os.path.abspath(target))).relative_to(Path(os.path.normpath(os.path.abspath(root))))
        except ValueError as exc:
            raise ValueError(f"path: expected location under {name} root, got {relative!r}") from exc
        return target
    return Path(value)


def portable_payload(value: Any, roots: Mapping[str, str | Path]) -> Any:
    """Replace absolute strings in copied payloads with portable root references."""
    if isinstance(value, Mapping):
        return {key: portable_payload(item, roots) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable_payload(item, roots) for item in value]
    if isinstance(value, str) and Path(value).is_absolute():
        try:
            return portable_path(value, roots)
        except ValueError:
            return f"unresolved:{Path(value).name}"
    return value


def sha256_file(path: str | Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_tile(tile: str, roots: Sequence[Path]) -> tuple[Path, dict[str, Any] | None]:
    """Return the first-root tile and custody metadata when roots overlap."""
    holdings = []
    for root in roots:
        candidates = [root / f"{tile}{suffix}" for suffix in (".jpg", ".png", ".jpeg")]
        files = [path for path in candidates if path.is_file()]
        digests = [sha256_file(path) for path in files]
        if len(set(digests)) > 1:
            raise ValueError(f"tile {tile}: expected one file in {root}, got {len(files)}")
        if files:
            holdings.append(
                {
                    "root": str(root),
                    "files": [
                        {"path": str(path), "sha256": digest} for path, digest in zip(files, digests, strict=True)
                    ],
                }
            )
    if not holdings:
        raise ValueError(f"tile: expected image for {tile}, got missing")
    used = Path(holdings[0]["files"][0]["path"])
    duplicate = None
    if len(holdings) > 1:
        duplicate = {"tile": tile, "roots": holdings, "used_root": holdings[0]["root"]}
    return used, duplicate


def divergent_duplicate(duplicate: Mapping[str, Any]) -> bool:
    """Return whether a cross-root duplicate contains differing bytes."""
    digests = {file["sha256"] for holding in duplicate["roots"] for file in holding["files"]}
    return len(digests) > 1


def _validate_contents(path: Path, kind: str) -> None:
    if kind == "json":
        with path.open("r", encoding="utf-8") as handle:
            json.load(handle)
    elif kind == "npz":
        with np.load(path, allow_pickle=False) as npz_file:
            for key in npz_file.files:
                np.asarray(npz_file[key])
    elif kind == "torch":
        load_torch_artifact(path)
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
    except Exception as exc:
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
        import torch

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
        with tempfile.NamedTemporaryFile(
            mode="w+b", dir=target.parent, prefix=f".{target.name}.", delete=False
        ) as handle:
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

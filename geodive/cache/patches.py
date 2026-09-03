"""Encode ordered fp16 gallery and query patch-token caches."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from geodive.cache.image import encode_gallery, encode_queries
from geodive.cache.schema import BoundCacheInfo, PatchCacheInfo, validate_patch_cache
from geodive.data.evalset import Dense20KEvalSet
from geodive.io import ArtifactInfo, artifact_sibling, atomic_write, sha256_file


def _write_npy(path: Path, values: np.ndarray, mode: str) -> ArtifactInfo:
    if path.exists() and mode == "error":
        raise FileExistsError(f"path: expected absent for mode error, got {path}")
    if path.exists() and mode == "resume":
        loaded = np.load(path, mmap_mode="r", allow_pickle=False)
        if loaded.shape != values.shape or loaded.dtype != values.dtype:
            raise ValueError(f"path: expected NPY {values.shape}/{values.dtype}, got {loaded.shape}/{loaded.dtype}")
        return ArtifactInfo(path, sha256_file(path), path.stat().st_size, "npy", False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            np.save(handle, values, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    loaded = np.load(path, mmap_mode="r", allow_pickle=False)
    if loaded.shape != values.shape or loaded.dtype != values.dtype:
        raise ValueError(f"path: expected NPY {values.shape}/{values.dtype}, got {loaded.shape}/{loaded.dtype}")
    return ArtifactInfo(path, sha256_file(path), path.stat().st_size, "npy", True)


def _validate_identity(evalset: Dense20KEvalSet, bound_cache: BoundCacheInfo) -> None:
    metadata = bound_cache.metadata
    if list(evalset.gallery_ids) != list(metadata.get("node_ids", [])):
        raise ValueError("evalset.gallery_ids: expected bound-cache node order, got mismatch")
    if list(evalset.categories) != list(metadata.get("categories", [])):
        raise ValueError("evalset.categories: expected bound-cache query order, got mismatch")
    with np.load(artifact_sibling(bound_cache.stem, ".npz"), allow_pickle=False) as archive:
        targets = np.asarray(archive["gt"], dtype=np.int64)
    if not np.array_equal(evalset.ground_truth(), targets):
        raise ValueError("evalset.ground_truth: expected bound-cache target order, got mismatch")
    query_ids = metadata.get("query_ids")
    if query_ids is not None and list(evalset.query_ids) != list(query_ids):
        raise ValueError("evalset.query_ids: expected bound-cache query ids, got mismatch")


def _preflight(
    stem: Path, bound_cache: BoundCacheInfo, source: str, mode: str,
) -> PatchCacheInfo | None:
    paths = (
        artifact_sibling(stem, ".gallery.npy"), artifact_sibling(stem, ".query.npy"),
        artifact_sibling(stem, ".patch.json"),
    )
    present = tuple(path.is_file() for path in paths)
    if mode == "resume" and all(present):
        return validate_patch_cache(stem, bound_cache, expected_source=source)
    if mode == "resume" and any(present):
        raise ValueError(f"patch cache: expected complete trio for resume, got {present}")
    if mode == "error" and any(path.exists() for path in paths):
        raise FileExistsError(f"patch cache: expected absent trio, got {stem}")
    return None


def build_patch_cache(
    evalset: Dense20KEvalSet, encoder: Any, bound_cache: BoundCacheInfo,
    stem: str | Path, *, batch_size: int = 128, workers: int = 8,
    mode: str = "error",
) -> PatchCacheInfo:
    """Write one fp16 patch tensor pair with inferred token count."""
    if not hasattr(encoder.model, "encode_with_patches"):
        raise ValueError(f"encoder: expected patch-capable checkpoint model, got {type(encoder.model).__name__}")
    _validate_identity(evalset, bound_cache)
    target = Path(stem)
    resumed = _preflight(target, bound_cache, str(encoder.name), mode)
    if resumed is not None:
        return resumed
    gallery = encode_gallery(
        evalset, encoder.preprocess,
        lambda batch: encoder.model.encode_with_patches(batch.to(encoder.device), role="gallery")[1].cpu(),
        batch_size, workers,
    )
    queries = encode_queries(
        evalset, encoder.preprocess,
        lambda batch: encoder.model.encode_with_patches(batch.to(encoder.device), role="query")[1].cpu(),
        batch_size, workers,
    )
    if gallery.shape[1:] != queries.shape[1:] or gallery.shape[2] != bound_cache.dimension:
        raise ValueError(f"patches: expected aligned [N,P,{bound_cache.dimension}], got {gallery.shape} and {queries.shape}")
    _write_npy(
        artifact_sibling(target, ".gallery.npy"), gallery.numpy().astype(np.float16), mode,
    )
    _write_npy(
        artifact_sibling(target, ".query.npy"), queries.numpy().astype(np.float16), mode,
    )
    metadata = {
        "schema_version": 1, "modality": "image_patches",
        "bound_identity": bound_cache.identity, "patch_count": int(gallery.shape[1]),
        "dimension": int(gallery.shape[2]), "n_nodes": int(gallery.shape[0]),
        "n_queries": int(queries.shape[0]), "dtype": "float16",
        "source": str(encoder.name),
    }
    atomic_write(artifact_sibling(target, ".patch.json"), metadata, kind="json", mode=mode)
    return validate_patch_cache(
        target, bound_cache, expected_patches=int(gallery.shape[1]),
        expected_source=str(encoder.name),
    )


__all__ = ["build_patch_cache"]

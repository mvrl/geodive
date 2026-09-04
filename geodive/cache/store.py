"""Read and atomically write modality-neutral bound-cache pairs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from geodive.cache.schema import BoundCacheInfo, validate_bound_cache
from geodive.io import artifact_sibling, atomic_write
from geodive.tree import PyramidTree, tree_from_metadata


def _preflight_pair(stem: Path, mode: str) -> BoundCacheInfo | None:
    paths = (artifact_sibling(stem, ".npz"), artifact_sibling(stem, ".json"))
    present = tuple(path.is_file() for path in paths)
    if mode == "resume" and all(present):
        return validate_bound_cache(stem)
    if mode == "resume" and any(present):
        raise ValueError(f"cache: expected complete pair for resume, got {present}")
    if mode == "error" and any(path.exists() for path in paths):
        raise FileExistsError(f"cache: expected absent pair, got {stem}")
    return None


def write_bound_cache(
    stem: str | Path,
    arrays: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    *,
    mode: str,
) -> BoundCacheInfo:
    """Atomically write and validate an NPZ and JSON cache pair."""
    target = Path(stem)
    resumed = _preflight_pair(target, mode)
    if resumed is not None:
        return resumed
    write_mode = "replace" if mode == "replace" else "error"
    atomic_write(artifact_sibling(target, ".npz"), dict(arrays), kind="npz", mode=write_mode)
    atomic_write(artifact_sibling(target, ".json"), dict(metadata), kind="json", mode=write_mode)
    return validate_bound_cache(target)


def load_bound_cache(
    stem: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any], PyramidTree, BoundCacheInfo]:
    """Load one validated cache pair and its exact-link tree."""
    info = validate_bound_cache(stem)
    source = Path(stem)
    with np.load(artifact_sibling(source, ".npz"), allow_pickle=False) as npz_file:
        arrays = {key: np.asarray(npz_file[key]) for key in npz_file.files}
    metadata = json.loads(artifact_sibling(source, ".json").read_text(encoding="utf-8"))
    tree = tree_from_metadata(metadata)
    return arrays, metadata, tree, info


__all__ = ["load_bound_cache", "write_bound_cache"]

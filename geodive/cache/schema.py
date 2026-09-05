"""Validate bound caches and unit-normalized patch-token caches."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from geodive.io import artifact_sibling, sha256_file
from geodive.tree import parent_id

BOUND_ARRAYS = (
    "node_emb",
    "query_emb",
    "gt",
    "size_fracs",
    "anc_idx",
    "gap",
    "query_idx",
    "target_score",
    "dzoom",
)


@dataclass(frozen=True)
class CacheExpectation:
    """Describe optional identity requirements for an external cache."""

    modality: str | None = None
    dataset: str | None = None
    encoder: str | None = None
    crop: Mapping[str, Any] | None = None
    source: Any = None


@dataclass(frozen=True)
class BoundCacheInfo:
    """Describe a validated bound-cache pair."""

    stem: Path
    identity: str
    modality: str
    shapes: Mapping[str, tuple[int, ...]]
    dtypes: Mapping[str, str]
    metadata: Mapping[str, Any]
    content_identity: str = ""

    @property
    def n_nodes(self) -> int:
        return self.shapes["node_emb"][0]

    @property
    def n_queries(self) -> int:
        return self.shapes["query_emb"][0]

    @property
    def dimension(self) -> int:
        return self.shapes["node_emb"][1]


@dataclass(frozen=True)
class PatchCacheInfo:
    """Describe a validated gallery/query patch-cache pair."""

    stem: Path
    gallery_shape: tuple[int, ...]
    query_shape: tuple[int, ...]
    dtype: str
    modality: str
    bound_identity: str
    metadata: Mapping[str, Any]


def _load_metadata(path: Path) -> dict[str, Any]:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"metadata: expected readable JSON, got {path}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"metadata: expected mapping, got {type(metadata).__name__}")
    return metadata


def _array_schema(path: Path) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"arrays: expected NPZ file, got {path}")
    try:
        with np.load(path, allow_pickle=False) as npz_file:
            missing = sorted(set(BOUND_ARRAYS).difference(npz_file.files))
            if missing:
                raise ValueError(f"arrays: expected keys {list(BOUND_ARRAYS)!r}, got missing {missing!r}")
            shapes = {}
            dtypes = {}
            for key in BOUND_ARRAYS:
                array = npz_file[key]
                shapes[key] = tuple(int(value) for value in array.shape)
                dtypes[key] = str(array.dtype)
            expected_dtypes = {
                "node_emb": "float32",
                "query_emb": "float32",
                "size_fracs": "float32",
                "gap": "float32",
                "target_score": "float32",
                "gt": "int64",
                "anc_idx": "int64",
                "query_idx": "int64",
                "dzoom": "int64",
            }
            bad = {key: dtypes[key] for key in BOUND_ARRAYS if dtypes[key] != expected_dtypes[key]}
            if bad:
                raise ValueError(f"arrays.dtype: expected {expected_dtypes}, got {bad}")
    except OSError as exc:
        raise ValueError(f"arrays: expected readable NPZ, got {path}") from exc
    return shapes, dtypes


def _validate_shapes(metadata: Mapping[str, Any], shapes: Mapping[str, tuple[int, ...]]) -> None:
    nodes, queries = shapes["node_emb"], shapes["query_emb"]
    if len(nodes) != 2 or len(queries) != 2 or nodes[1] != queries[1]:
        raise ValueError(f"embeddings: expected aligned 2-D arrays, got {nodes} and {queries}")
    n_nodes, n_queries = nodes[0], queries[0]
    if shapes["gt"] != (n_queries,) or shapes["size_fracs"] != (n_queries,):
        raise ValueError(f"query arrays: expected length {n_queries}, got {shapes['gt']} and {shapes['size_fracs']}")
    gap_shapes = {shapes[key] for key in ("anc_idx", "gap", "query_idx", "target_score", "dzoom")}
    if len(gap_shapes) != 1:
        raise ValueError(f"gap arrays: expected equal shapes, got {sorted(gap_shapes)!r}")
    gap_shape = next(iter(gap_shapes))
    if len(gap_shape) != 1:
        raise ValueError(f"gap arrays: expected 1-D arrays, got {gap_shape}")
    if metadata.get("n_queries") != n_queries or metadata.get("n_gap_rows") != gap_shape[0]:
        raise ValueError(
            f"metadata counts: expected {(n_queries, gap_shape[0])}, "
            f"got {(metadata.get('n_queries'), metadata.get('n_gap_rows'))}"
        )
    if gap_shape[0] == 0:
        nodes = [str(value) for value in metadata.get("node_ids", ())]
        present = set(nodes)
        parentless = sum(parent_id(tile) not in present for tile in nodes)
        raise ValueError(
            "n_gap_rows: expected at least one ancestor row, got 0; no parent tiles "
            f"present for queries ({parentless} tiles without parents)"
        )
    if len(metadata.get("node_ids", ())) != n_nodes or len(metadata.get("categories", ())) != n_queries:
        raise ValueError(f"metadata identity: expected {n_nodes} nodes and {n_queries} categories, got mismatch")
    if "query_ids" in metadata and len(metadata["query_ids"]) != n_queries:
        raise ValueError(f"metadata.query_ids: expected {n_queries} values, got {len(metadata['query_ids'])}")


def _validate_indices(path: Path, n_nodes: int, n_queries: int) -> None:
    with np.load(path, allow_pickle=False) as npz_file:
        gt = np.asarray(npz_file["gt"])
        query_idx = np.asarray(npz_file["query_idx"])
        anc_idx = np.asarray(npz_file["anc_idx"])
    if np.any((gt < 0) | (gt >= n_nodes)):
        raise ValueError(f"gt: expected integer indices in [0, {n_nodes}), got invalid values")
    if np.any((query_idx < 0) | (query_idx >= n_queries)):
        raise ValueError(f"query_idx: expected integer indices in [0, {n_queries}), got invalid values")
    if np.any((anc_idx < 0) | (anc_idx >= n_nodes)):
        raise ValueError(f"anc_idx: expected integer indices in [0, {n_nodes}), got invalid values")


def _identity(metadata: Mapping[str, Any], modality: str) -> str:
    identity = {
        "modality": modality,
        "dataset": metadata.get("dataset"),
        "encoder": metadata.get("encoder"),
        "node_ids": metadata.get("node_ids"),
        "n_queries": metadata.get("n_queries"),
        "query_crop": metadata.get("query_crop"),
        "source": metadata.get("source"),
    }
    if "query_ids" in metadata:
        identity["query_ids"] = metadata["query_ids"]
    for key in ("evalset_sampling", "tile_px", "categories_source"):
        if key in metadata:
            identity[key] = metadata[key]
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _content_identity(metadata: Mapping[str, Any], arrays_path: Path) -> str:
    payload = {
        "arrays_sha256": sha256_file(arrays_path),
        "metadata": metadata,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _check_expectation(metadata: Mapping[str, Any], modality: str, expected: CacheExpectation) -> None:
    fields = {"modality": modality, "dataset": metadata.get("dataset"), "encoder": metadata.get("encoder")}
    for field, actual in fields.items():
        wanted = getattr(expected, field)
        if wanted is not None and actual != wanted:
            raise ValueError(f"{field}: expected {wanted!r}, got {actual!r}")
    if expected.crop is not None:
        actual_crop = metadata.get("query_crop")
        if not isinstance(actual_crop, Mapping):
            raise ValueError(f"query_crop: expected mapping, got {type(actual_crop).__name__}")
        for key, wanted in expected.crop.items():
            if actual_crop.get(key) != wanted:
                raise ValueError(f"query_crop.{key}: expected {wanted!r}, got {actual_crop.get(key)!r}")
    if expected.source is not None and metadata.get("source") != expected.source:
        raise ValueError(f"source: expected {expected.source!r}, got {metadata.get('source')!r}")


def validate_bound_cache(
    stem: str | Path,
    expected: CacheExpectation | None = None,
) -> BoundCacheInfo:
    """Validate a bound cache and return its identity."""
    stem_path = Path(stem)
    metadata = _load_metadata(artifact_sibling(stem_path, ".json"))
    shapes, dtypes = _array_schema(artifact_sibling(stem_path, ".npz"))
    _validate_shapes(metadata, shapes)
    _validate_indices(artifact_sibling(stem_path, ".npz"), shapes["node_emb"][0], shapes["query_emb"][0])
    modality = str(metadata.get("modality", metadata.get("query_modality", "image")))
    if modality not in {"image", "text"}:
        raise ValueError(f"modality: expected image or text, got {modality!r}")
    link_mode = str(metadata.get("link_mode", "exact"))
    if link_mode != "exact":
        raise ValueError(f"link_mode: expected 'exact', got {link_mode!r}")
    if modality == "text" and metadata.get("size_fracs_are_placeholder"):
        with np.load(artifact_sibling(stem_path, ".npz"), allow_pickle=False) as npz_file:
            if not np.all(np.asarray(npz_file["size_fracs"]) == 1):
                raise ValueError("size_fracs: expected all ones for text placeholder, got other values")
    if expected is not None:
        _check_expectation(metadata, modality, expected)
    content_identity = _content_identity(
        metadata,
        artifact_sibling(stem_path, ".npz"),
    )
    return BoundCacheInfo(
        stem_path,
        _identity(metadata, modality),
        modality,
        shapes,
        dtypes,
        metadata,
        content_identity,
    )


def _patch_metadata(stem: Path) -> dict[str, Any] | None:
    """Read the optional patch sidecar when present."""
    path = artifact_sibling(stem, ".patch.json")
    return _load_metadata(path) if path.is_file() else None


def _validate_patch_norms(values: np.ndarray, path: Path) -> None:
    """Check at most 1024 evenly spaced token norms in fp32 with fp16 rounding tolerance."""
    count = values.shape[0] * values.shape[1]
    if count == 0:
        raise ValueError(f"patch_cache: expected non-empty patch tokens in {path}, got {values.shape}")
    indices = np.linspace(0, count - 1, min(count, 1024), dtype=np.int64)
    sample = np.asarray(values[indices // values.shape[1], indices % values.shape[1]], dtype=np.float32)
    norms = np.linalg.norm(sample, axis=-1)
    invalid = ~np.isclose(norms, 1.0, rtol=0.0, atol=1e-3)
    if invalid.any():
        raise ValueError(
            f"patch_cache: expected unit-normalized tokens in {path}, got sampled norm {norms[invalid][0]}"
        )


def validate_patch_cache(
    stem: str | Path,
    bound_cache: BoundCacheInfo,
    *,
    expected_patches: int | None = None,
    expected_source: Any = None,
) -> PatchCacheInfo:
    """Validate paired NPY tensors, sampled unit token norms, and their bound-cache identity."""
    stem_path = Path(stem)
    gallery_path = artifact_sibling(stem_path, ".gallery.npy")
    query_path = artifact_sibling(stem_path, ".query.npy")
    if not gallery_path.is_file() or not query_path.is_file():
        missing = gallery_path if not gallery_path.is_file() else query_path
        raise ValueError(f"patch cache: expected paired NPY files, got missing {missing}")
    gallery = np.load(gallery_path, mmap_mode="r", allow_pickle=False)
    queries = np.load(query_path, mmap_mode="r", allow_pickle=False)
    if gallery.ndim != 3 or queries.ndim != 3:
        raise ValueError(f"patch shape: expected 3-D arrays, got {gallery.shape} and {queries.shape}")
    expected_counts = (bound_cache.n_nodes, bound_cache.n_queries)
    if (gallery.shape[0], queries.shape[0]) != expected_counts:
        raise ValueError(
            f"patch identity: expected counts {expected_counts}, got {(gallery.shape[0], queries.shape[0])}"
        )
    if gallery.shape[1:] != queries.shape[1:] or gallery.shape[2] != bound_cache.dimension:
        raise ValueError(
            f"patch layout: expected shared width {bound_cache.dimension}, got {gallery.shape} and {queries.shape}"
        )
    if gallery.dtype != queries.dtype:
        raise ValueError(f"patch dtype: expected equal dtypes, got {gallery.dtype} and {queries.dtype}")
    if expected_patches is not None and gallery.shape[1] != expected_patches:
        raise ValueError(f"patch count: expected {expected_patches}, got {gallery.shape[1]}")
    metadata = _patch_metadata(stem_path)
    modality = "image_patches"
    if metadata is not None:
        modality = str(metadata.get("modality", ""))
        if modality != "image_patches":
            raise ValueError(f"modality: expected image_patches, got {modality!r}")
        recorded_identity = metadata.get("bound_identity")
        if recorded_identity != bound_cache.identity:
            raise ValueError(f"bound_identity: expected {bound_cache.identity}, got {recorded_identity}")
        if expected_source is not None and metadata.get("source") != expected_source:
            raise ValueError(f"source: expected {expected_source!r}, got {metadata.get('source')!r}")
    elif expected_source is not None:
        raise ValueError(f"source: expected {expected_source!r}, got no sidecar")
    _validate_patch_norms(gallery, gallery_path)
    _validate_patch_norms(queries, query_path)
    return PatchCacheInfo(
        stem_path,
        tuple(gallery.shape),
        tuple(queries.shape),
        str(gallery.dtype),
        modality,
        bound_cache.identity,
        metadata or {},
    )


__all__ = [
    "BOUND_ARRAYS",
    "BoundCacheInfo",
    "CacheExpectation",
    "PatchCacheInfo",
    "validate_bound_cache",
    "validate_patch_cache",
]

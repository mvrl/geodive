"""Encode ordered image galleries and queries into bound-cache pairs."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from geodive.bounds.targets import object_ancestor_gaps
from geodive.cache.schema import BoundCacheInfo, validate_bound_cache
from geodive.data.evalset import Dense20KEvalSet
from geodive.io import artifact_sibling, atomic_write
from geodive.tree import PyramidTree, tree_from_metadata


class _GalleryRows(Dataset):
    def __init__(
        self, evalset: Dense20KEvalSet, rows: list[int], preprocess: Callable,
    ) -> None:
        self.evalset, self.rows, self.preprocess = evalset, rows, preprocess

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.preprocess(self.evalset.fetch_image(self.rows[index]))


class _QueryRows(Dataset):
    def __init__(
        self, evalset: Dense20KEvalSet, queries: list[Any], preprocess: Callable,
    ) -> None:
        self.evalset, self.queries, self.preprocess = evalset, queries, preprocess

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.preprocess(self.evalset.crop(self.queries[index]))


def _loader(dataset: Dataset, batch_size: int, workers: int) -> DataLoader:
    kwargs: dict[str, Any] = {
        "batch_size": batch_size, "shuffle": False, "num_workers": workers,
        "persistent_workers": workers > 0,
        "pin_memory": torch.cuda.is_available(),
    }
    if workers:
        kwargs["prefetch_factor"] = 4
    return DataLoader(dataset, **kwargs)


def _encode(
    dataset: Dataset, encode_fn: Callable[[torch.Tensor], torch.Tensor],
    batch_size: int, workers: int,
) -> torch.Tensor:
    chunks = [encode_fn(batch).detach().cpu() for batch in _loader(dataset, batch_size, workers)]
    if not chunks:
        raise ValueError("dataset: expected at least one image, got empty")
    return torch.cat(chunks)


def _sorted_order(rows: list[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(np.asarray(rows), kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return order, inverse


def encode_gallery(
    evalset: Dense20KEvalSet, preprocess: Callable,
    encode_fn: Callable[[torch.Tensor], torch.Tensor], batch_size: int, workers: int,
) -> torch.Tensor:
    """Encode gallery rows in their frozen node order."""
    rows = np.asarray(evalset.gallery_rows)
    order, inverse = _sorted_order(rows)
    encoded = _encode(
        _GalleryRows(evalset, rows[order].tolist(), preprocess),
        encode_fn, batch_size, workers,
    )
    return encoded[inverse]


def encode_queries(
    evalset: Dense20KEvalSet, preprocess: Callable,
    encode_fn: Callable[[torch.Tensor], torch.Tensor], batch_size: int, workers: int,
) -> torch.Tensor:
    """Encode crop queries in their frozen query order."""
    rows = [evalset.tile_to_row[query.target_id] for query in evalset.queries]
    order, inverse = _sorted_order(rows)
    queries = [evalset.queries[int(index)] for index in order]
    encoded = _encode(
        _QueryRows(evalset, queries, preprocess), encode_fn, batch_size, workers,
    )
    return encoded[inverse]


def _cache_payload(
    evalset: Dense20KEvalSet, node_embeddings: np.ndarray,
    query_embeddings: np.ndarray, encoder_name: str, tree: PyramidTree,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    gaps = object_ancestor_gaps(query_embeddings, evalset.target_ids, node_embeddings, tree)
    arrays = {
        "node_emb": node_embeddings.astype(np.float32),
        "query_emb": query_embeddings.astype(np.float32),
        "gt": evalset.ground_truth(), "size_fracs": evalset.size_fracs.astype(np.float32),
        "anc_idx": gaps["anc_idx"], "gap": gaps["gap"], "query_idx": gaps["query_idx"],
        "target_score": gaps["target_score"], "dzoom": gaps["dzoom"],
    }
    metadata = {
        "schema_version": 1, "modality": "image", "band": None,
        "node_ids": list(evalset.gallery_ids),
        "query_ids": list(evalset.query_ids), "dataset": evalset.name, "encoder": encoder_name,
        "categories": list(evalset.categories), "n_queries": len(evalset.queries),
        "n_gap_rows": len(gaps["gap"]), "link_mode": "exact",
        "evalset_sampling": {
            "num_queries": evalset.num_queries, "seed": evalset.seed,
            "min_pixel_area": evalset.min_pixel_area,
            "gallery_size": evalset.gallery_size,
        },
        "tile_px": evalset.tile_px,
        "categories_source": evalset.categories_source,
        "query_crop": {
            "crop_padding": evalset.crop_padding,
            "min_pad_px": evalset.min_pad_px,
            "crop_fill_value": [float(value) for value in evalset.crop_fill_value],
        },
        "tree": _tree_metadata(tree),
    }
    return arrays, metadata


def _gap_tree(evalset: Dense20KEvalSet) -> PyramidTree:
    tree = PyramidTree(evalset.gallery_ids, link_mode="exact")
    view = tree.index_view()
    target_rows = [tree.index_of.get(target) for target in evalset.target_ids]
    if not any(row is not None and view.parent[row] >= 0 for row in target_rows):
        parentless = len(view.roots)
        raise ValueError(
            "ancestor_gap_rows: expected at least one query target with a present "
            f"parent tile, got 0; no parent tiles present for query targets "
            f"({parentless} tiles without parents)"
        )
    return tree


def _histogram(values: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(values, return_counts=True)
    return {str(int(key)): int(count) for key, count in zip(unique, counts, strict=True)}


def _tree_metadata(tree: PyramidTree) -> dict[str, Any]:
    view = tree.index_view()
    branches = np.asarray([len(row) for row in view.children if len(row)], dtype=np.float64)
    output = dict(tree.stats())
    output.update({
        "median_branching": float(np.median(branches)) if len(branches) else 0.0,
        "depth_hist": _histogram(view.depth), "zoom_hist": _histogram(view.zoom),
    })
    return output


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
    stem: str | Path, arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any],
    *, mode: str,
) -> BoundCacheInfo:
    """Atomically write and validate a compatible cache pair."""
    target = Path(stem)
    resumed = _preflight_pair(target, mode)
    if resumed is not None:
        return resumed
    write_mode = "replace" if mode == "replace" else "error"
    atomic_write(artifact_sibling(target, ".npz"), dict(arrays), kind="npz", mode=write_mode)
    atomic_write(artifact_sibling(target, ".json"), dict(metadata), kind="json", mode=write_mode)
    return validate_bound_cache(target)


def _validate_resumed_cache(
    info: BoundCacheInfo, evalset: Dense20KEvalSet, encoder_name: str,
) -> None:
    metadata = info.metadata
    expected = {
        "node_ids": list(evalset.gallery_ids), "categories": list(evalset.categories),
        "dataset": evalset.name,
        "encoder": encoder_name,
        "evalset_sampling": {
            "num_queries": evalset.num_queries, "seed": evalset.seed,
            "min_pixel_area": evalset.min_pixel_area,
            "gallery_size": evalset.gallery_size,
        },
        "tile_px": evalset.tile_px,
        "categories_source": evalset.categories_source,
        "query_crop": {
            "crop_padding": evalset.crop_padding,
            "min_pad_px": evalset.min_pad_px,
            "crop_fill_value": [float(value) for value in evalset.crop_fill_value],
        },
    }
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if "query_ids" in metadata and metadata["query_ids"] != list(evalset.query_ids):
        mismatches.append("query_ids")
    if mismatches:
        raise ValueError(f"cache identity: expected current evalset and encoder, got {mismatches}")


def build_image_cache(
    evalset: Dense20KEvalSet, encoder: Any, stem: str | Path, *,
    batch_size: int = 256, workers: int = 8, mode: str = "error",
) -> BoundCacheInfo:
    """Encode one evaluation set and emit its bound-cache pair."""
    target = Path(stem)
    resumed = _preflight_pair(target, mode)
    if resumed is not None:
        _validate_resumed_cache(resumed, evalset, str(encoder.name))
        return resumed
    tree = _gap_tree(evalset)
    gallery = encode_gallery(
        evalset, encoder.preprocess,
        lambda batch: encoder.encode(batch, role="gallery"), batch_size, workers,
    )
    queries = encode_queries(
        evalset, encoder.preprocess,
        lambda batch: encoder.encode(batch, role="query"), batch_size, workers,
    )
    arrays, metadata = _cache_payload(
        evalset, gallery.float().numpy(), queries.float().numpy(), str(encoder.name), tree,
    )
    return write_bound_cache(target, arrays, metadata, mode=mode)


def load_bound_cache(
    stem: str | Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any], PyramidTree, BoundCacheInfo]:
    """Load one validated cache pair and its exact-link tree."""
    info = validate_bound_cache(stem)
    source = Path(stem)
    with np.load(artifact_sibling(source, ".npz"), allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    metadata = json.loads(artifact_sibling(source, ".json").read_text(encoding="utf-8"))
    tree = tree_from_metadata(metadata)
    return arrays, metadata, tree, info


__all__ = [
    "build_image_cache", "encode_gallery", "encode_queries", "load_bound_cache",
    "write_bound_cache",
]

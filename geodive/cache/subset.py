"""Build deterministic complete-site subsets of bound caches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from geodive.cache.schema import BOUND_ARRAYS, BoundCacheInfo, validate_bound_cache
from geodive.io import artifact_sibling, atomic_write
from geodive.text_config import TextSubsetConfig
from geodive.tree import PyramidTree, subtree_members, tree_from_metadata


def _selected_nodes(tree: PyramidTree, n_sites: int, seed: int) -> tuple[np.ndarray, int]:
    roots = tree.index_view().roots
    if n_sites > len(roots):
        raise ValueError(f"n_sites: expected at most {len(roots)}, got {n_sites}")
    permutation = np.random.default_rng(seed).permutation(len(roots))
    selected_roots = sorted(permutation[:n_sites].tolist())
    members = subtree_members(tree)
    selected = np.unique(np.concatenate([members[int(roots[index])] for index in selected_roots]))
    return selected.astype(np.int64), len(roots)


def _subset_arrays(arrays: dict[str, np.ndarray], nodes: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    node_map = np.full(len(arrays["node_emb"]), -1, dtype=np.int64)
    node_map[nodes] = np.arange(len(nodes))
    queries = np.flatnonzero(node_map[arrays["gt"]] >= 0)
    query_map = np.full(len(arrays["query_emb"]), -1, dtype=np.int64)
    query_map[queries] = np.arange(len(queries))
    gap_mask = (query_map[arrays["query_idx"]] >= 0) & (node_map[arrays["anc_idx"]] >= 0)
    output = {
        "node_emb": arrays["node_emb"][nodes],
        "query_emb": arrays["query_emb"][queries],
        "gt": node_map[arrays["gt"][queries]],
        "size_fracs": arrays["size_fracs"][queries],
        "anc_idx": node_map[arrays["anc_idx"][gap_mask]],
        "gap": arrays["gap"][gap_mask],
        "query_idx": query_map[arrays["query_idx"][gap_mask]],
        "target_score": arrays["target_score"][gap_mask],
        "dzoom": arrays["dzoom"][gap_mask],
    }
    if len(queries) == 0:
        raise ValueError("subset queries: expected at least one retained target, got zero")
    return output, queries


def _subset_metadata(
    source: BoundCacheInfo,
    arrays: dict[str, np.ndarray],
    nodes: np.ndarray,
    queries: np.ndarray,
    config: TextSubsetConfig,
    total_sites: int,
) -> dict[str, Any]:
    metadata, query_count = dict(source.metadata), source.n_queries
    node_ids = [source.metadata["node_ids"][int(index)] for index in nodes]
    for key in ("categories", "query_ids", "source_query_indices", "query_src_idx"):
        values = source.metadata.get(key)
        if values is None:
            continue
        if not isinstance(values, list) or len(values) != query_count:
            actual = len(values) if isinstance(values, list) else type(values).__name__
            raise ValueError(f"metadata.{key}: expected {query_count} values, got {actual}")
        metadata[key] = [values[int(index)] for index in queries]
    metadata.update(
        {
            "node_ids": node_ids,
            "n_queries": len(queries),
            "n_gap_rows": len(arrays["gap"]),
            "parent_query_indices": [int(index) for index in queries],
            "subset": {
                "source_identity": source.content_identity,
                "seed": config.subset_seed,
                "n_sites": config.n_sites,
                "site_fraction": config.n_sites / total_sites,
            },
            "tree": PyramidTree(node_ids).stats(),
        }
    )
    return metadata


def build_cache_subset(config: TextSubsetConfig, mode: str) -> BoundCacheInfo:
    """Keep a seeded prefix of whole gallery sites and their answerable queries."""
    output = Path(config.output)
    source = validate_bound_cache(config.source_cache)
    paths = artifact_sibling(output, ".npz"), artifact_sibling(output, ".json")
    present = tuple(path.is_file() for path in paths)
    if mode == "resume" and all(present):
        resumed = validate_bound_cache(output)
        expected = {
            "source_identity": source.content_identity,
            "seed": config.subset_seed,
            "n_sites": config.n_sites,
        }
        actual = resumed.metadata.get("subset")
        if not isinstance(actual, dict) or any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError(f"subset: expected current source and selection, got {actual!r}")
        return resumed
    if mode == "resume" and any(present):
        raise ValueError(f"cache: expected complete pair for resume, got {present}")
    with np.load(artifact_sibling(source.stem, ".npz"), allow_pickle=False) as npz_file:
        source_arrays = {key: np.asarray(npz_file[key]) for key in BOUND_ARRAYS}
    tree = tree_from_metadata(source.metadata)
    nodes, total_sites = _selected_nodes(tree, config.n_sites, config.subset_seed)
    arrays, queries = _subset_arrays(source_arrays, nodes)
    metadata = _subset_metadata(source, arrays, nodes, queries, config, total_sites)
    atomic_write(artifact_sibling(output, ".npz"), arrays, kind="npz", mode=mode)
    atomic_write(artifact_sibling(output, ".json"), metadata, kind="json", mode=mode)
    return validate_bound_cache(output)


__all__ = ["build_cache_subset"]

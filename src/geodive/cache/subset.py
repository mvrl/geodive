"""Create deterministic site subsets while preserving cache row identity."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geodive.cache.image import _tree_metadata, load_bound_cache, write_bound_cache
from geodive.cache.schema import BoundCacheInfo
from geodive.protocol import node_root_index
from geodive.tree import PyramidTree


def _selected_rows(tree: Any, sites: Sequence[str]) -> np.ndarray:
    unknown = sorted(set(sites).difference(tree.index_of))
    if unknown:
        raise ValueError(f"subset_sites: expected node ids in cache, got unknown {unknown}")
    selected_roots = {tree.index_of[site] for site in sites}
    roots = node_root_index(tree)
    rows = np.flatnonzero(np.isin(roots, list(selected_roots))).astype(np.int64)
    if not len(rows):
        raise ValueError("subset_sites: expected at least one selected node, got empty")
    return rows


def _subset_arrays(
    arrays: dict[str, np.ndarray], node_rows: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    node_map = np.full(len(arrays["node_emb"]), -1, dtype=np.int64)
    node_map[node_rows] = np.arange(len(node_rows))
    query_rows = np.flatnonzero(node_map[arrays["gt"]] >= 0).astype(np.int64)
    query_map = np.full(len(arrays["query_emb"]), -1, dtype=np.int64)
    query_map[query_rows] = np.arange(len(query_rows))
    gap_keep = (node_map[arrays["anc_idx"]] >= 0) & (query_map[arrays["query_idx"]] >= 0)
    output = {
        "node_emb": arrays["node_emb"][node_rows], "query_emb": arrays["query_emb"][query_rows],
        "gt": node_map[arrays["gt"][query_rows]], "size_fracs": arrays["size_fracs"][query_rows],
        "anc_idx": node_map[arrays["anc_idx"][gap_keep]], "gap": arrays["gap"][gap_keep],
        "query_idx": query_map[arrays["query_idx"][gap_keep]],
        "target_score": arrays["target_score"][gap_keep], "dzoom": arrays["dzoom"][gap_keep],
    }
    return output, query_rows, gap_keep


def build_site_subset(
    source: str | Path, output: str | Path, sites: Sequence[str], *, mode: str = "error",
) -> BoundCacheInfo:
    """Write a source-ordered cache restricted to complete selected roots."""
    arrays, metadata, tree, source_info = load_bound_cache(source)
    node_rows = _selected_rows(tree, sites)
    subset, query_rows, _ = _subset_arrays(arrays, node_rows)
    categories = list(metadata["categories"])
    query_ids = metadata.get("query_ids")
    node_ids = [metadata["node_ids"][row] for row in node_rows]
    updated = dict(metadata)
    updated.update({
        "node_ids": node_ids,
        "categories": [categories[row] for row in query_rows],
        "n_queries": len(query_rows), "n_gap_rows": len(subset["gap"]),
        "source": {"bound_identity": source_info.identity}, "subset_sites": list(sites),
        "tree": _tree_metadata(PyramidTree(node_ids, link_mode="exact")),
    })
    if query_ids is not None:
        updated["query_ids"] = [query_ids[row] for row in query_rows]
    return write_bound_cache(output, subset, updated, mode=mode)


__all__ = ["build_site_subset"]

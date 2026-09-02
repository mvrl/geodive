"""Build sampled and exact subtree targets plus cache gap rows."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from geodive.tree import PyramidTree, parse_tile_id, subtree_members


def _padded_members(
    members: Sequence[Sequence[int]],
    train_node_mask: np.ndarray,
    max_descendants: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Sample or edge-pad each internal training subtree to one width."""
    if max_descendants <= 0:
        raise ValueError(
            f"max_descendants: expected positive integer, got {max_descendants}"
        )
    train_mask = np.asarray(train_node_mask, dtype=np.bool_)
    if train_mask.shape != (len(members),):
        raise ValueError(
            f"train_node_mask: expected shape ({len(members)},), got {train_mask.shape}"
        )
    internal = np.asarray(
        [index for index, row in enumerate(members) if train_mask[index] and len(row) > 1],
        dtype=np.int64,
    )
    padded = np.empty((len(internal), max_descendants), dtype=np.int64)
    for row, node in enumerate(internal):
        values = np.asarray(members[int(node)], dtype=np.int64)
        if len(values) >= max_descendants:
            padded[row] = rng.choice(values, max_descendants, replace=False)
        else:
            padded[row] = np.pad(
                values, (0, max_descendants - len(values)), mode="edge"
            )
    return internal, padded, {int(node): row for row, node in enumerate(internal)}


def sampled_subtree_max_targets(
    node_embeddings: torch.Tensor,
    query_embeddings: torch.Tensor,
    padded_members: torch.Tensor,
    member_rows: torch.Tensor,
) -> torch.Tensor:
    """Return subtree maxima for aligned query and sampled-member rows."""
    descendants = node_embeddings[padded_members[member_rows]]
    return torch.einsum("pmd,pd->pm", descendants, query_embeddings).max(1).values


def exact_descendant_maxima(cosine: np.ndarray, tree: PyramidTree) -> np.ndarray:
    """Max-pool node cosine over each inclusive subtree bottom-up."""
    values = np.asarray(cosine, dtype=np.float32)
    if values.ndim not in {1, 2} or values.shape[-1] != len(tree.nodes):
        raise ValueError(
            f"cosine: expected shape [N] or [Q, N] with N={len(tree.nodes)}, got {values.shape}"
        )
    output = values.copy()
    view = tree.index_view()
    for index in view.deepest_first:
        parent = int(view.parent[index])
        if parent >= 0:
            output[..., parent] = np.maximum(output[..., parent], output[..., int(index)])
    return output


def oracle_priority(cosine: np.ndarray, tree: PyramidTree) -> np.ndarray:
    """Max-pool node cosine over each inclusive subtree."""
    return exact_descendant_maxima(cosine, tree)


def _zoom(tile: str) -> int:
    parsed = parse_tile_id(tile)
    return parsed[0] if parsed is not None else -1


def _validate_gap_inputs(
    query_embeddings: np.ndarray,
    target_ids: Sequence[str],
    node_embeddings: np.ndarray,
    tree: PyramidTree,
) -> tuple[np.ndarray, np.ndarray]:
    queries = np.asarray(query_embeddings, dtype=np.float32)
    nodes = np.asarray(node_embeddings, dtype=np.float32)
    if queries.ndim != 2 or nodes.ndim != 2 or queries.shape[1] != nodes.shape[1]:
        raise ValueError(
            f"embeddings: expected aligned [Q, D] and [N, D], got {queries.shape} and {nodes.shape}"
        )
    if len(target_ids) != len(queries):
        raise ValueError(f"target_ids: expected {len(queries)} values, got {len(target_ids)}")
    if len(nodes) != len(tree.nodes):
        raise ValueError(f"node_embeddings: expected {len(tree.nodes)} rows, got {len(nodes)}")
    return queries, nodes


def object_ancestor_gaps(
    query_embeddings: np.ndarray,
    target_ids: Sequence[str],
    node_embeddings: np.ndarray,
    tree: PyramidTree,
) -> dict[str, np.ndarray]:
    """Return one cache row per query and strict present ancestor pair."""
    queries, nodes = _validate_gap_inputs(
        query_embeddings, target_ids, node_embeddings, tree
    )
    rows: dict[str, list[int | float]] = {
        "anc_idx": [], "gap": [], "dzoom": [], "query_idx": [],
        "target_score": [], "parent_score": [],
    }
    for query_index, raw_target in enumerate(target_ids):
        target = str(raw_target)
        target_index = tree.index_of.get(target)
        if target_index is None:
            continue
        query = queries[query_index]
        target_score = float(nodes[target_index] @ query)
        current = tree.parent(target)
        while current is not None:
            ancestor_index = tree.index_of[current]
            parent_score = float(nodes[ancestor_index] @ query)
            rows["anc_idx"].append(ancestor_index)
            rows["gap"].append(target_score - parent_score)
            rows["dzoom"].append(_zoom(target) - _zoom(current))
            rows["query_idx"].append(query_index)
            rows["target_score"].append(target_score)
            rows["parent_score"].append(parent_score)
            current = tree.parent(current)
    integer_fields = {"anc_idx", "dzoom", "query_idx"}
    return {
        key: np.asarray(value, dtype=np.int64 if key in integer_fields else np.float32)
        for key, value in rows.items()
    }


def subtree_member_rows(tree: PyramidTree) -> tuple[np.ndarray, ...]:
    """Return inclusive subtree members in stable accumulation order."""
    return subtree_members(tree)


__all__ = [
    "_padded_members",
    "exact_descendant_maxima",
    "object_ancestor_gaps",
    "oracle_priority",
    "sampled_subtree_max_targets",
    "subtree_member_rows",
]

"""Provide an immutable exact-link quadtree forest and subtree index views."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np


def parse_tile_id(tile: str) -> tuple[int, int, int] | None:
    """Parse the first three underscore-separated tile coordinates."""
    parts = str(tile).split("_")
    if len(parts) < 3:
        return None
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None


def parent_id(tile: str) -> str | None:
    """Return the immediate quadtree parent or None at an invalid root."""
    parsed = parse_tile_id(tile)
    if parsed is None or parsed[0] <= 0:
        return None
    zoom, x, y = parsed
    return f"{zoom - 1}_{x >> 1}_{y >> 1}"


def child_ids(tile: str) -> tuple[str, ...]:
    """Return the four immediate quadtree child identifiers."""
    parsed = parse_tile_id(tile)
    if parsed is None:
        return ()
    zoom, x, y = parsed
    return tuple(
        f"{zoom + 1}_{2 * x + dx}_{2 * y + dy}"
        for dx in (0, 1)
        for dy in (0, 1)
    )


def _readonly(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class TreeIndexView:
    """Expose node-aligned topology arrays for traversal and target building."""

    roots: np.ndarray
    parent: np.ndarray
    children: tuple[np.ndarray, ...]
    is_leaf: np.ndarray
    depth: np.ndarray
    zoom: np.ndarray
    deepest_first: np.ndarray

    @property
    def postorder(self) -> np.ndarray:
        """Return a child-before-parent accumulation order."""
        return self.deepest_first


def _parent_indices(nodes: tuple[str, ...], index_of: Mapping[str, int]) -> np.ndarray:
    parent = np.full(len(nodes), -1, dtype=np.int64)
    for index, tile in enumerate(nodes):
        candidate = parent_id(tile)
        if candidate is not None and candidate in index_of:
            parent[index] = index_of[candidate]
    return parent


def _child_indices(parent: np.ndarray) -> tuple[np.ndarray, ...]:
    rows: list[list[int]] = [[] for _ in range(len(parent))]
    for child, parent_index in enumerate(parent):
        if parent_index >= 0:
            rows[int(parent_index)].append(child)
    return tuple(_readonly(np.asarray(row, dtype=np.int64)) for row in rows)


def _depths(parent: np.ndarray) -> np.ndarray:
    depth = np.zeros(len(parent), dtype=np.int64)
    for index in range(len(parent)):
        current = index
        while parent[current] >= 0:
            depth[index] += 1
            current = int(parent[current])
    return depth


def _zooms(nodes: tuple[str, ...]) -> np.ndarray:
    values = np.full(len(nodes), -1, dtype=np.int64)
    for index, tile in enumerate(nodes):
        parsed = parse_tile_id(tile)
        if parsed is not None:
            values[index] = parsed[0]
    return values


def _validate_node_ids(nodes: tuple[str, ...]) -> None:
    invalid = []
    for tile in nodes:
        parsed = parse_tile_id(tile)
        if parsed is None or tile != "_".join(str(value) for value in parsed):
            invalid.append(tile)
    if invalid:
        raise ValueError(f"node_ids: expected canonical z_x_y values, got {invalid}")


@dataclass(frozen=True, init=False)
class PyramidTree:
    """Represent exact present-only quadtree links over an ordered node set."""

    nodes: tuple[str, ...]
    index_of: Mapping[str, int]
    _view: TreeIndexView

    def __init__(self, node_ids: Iterable[str], link_mode: str = "exact") -> None:
        if link_mode != "exact":
            raise ValueError(f"link_mode: expected 'exact', got {link_mode!r}")
        nodes = tuple(str(value) for value in node_ids)
        if len(set(nodes)) != len(nodes):
            raise ValueError(f"node_ids: expected unique values, got {len(nodes) - len(set(nodes))} duplicates")
        _validate_node_ids(nodes)
        index_of = MappingProxyType({tile: index for index, tile in enumerate(nodes)})
        parent = _readonly(_parent_indices(nodes, index_of))
        children = _child_indices(parent)
        depth = _readonly(_depths(parent))
        roots = _readonly(np.flatnonzero(parent < 0).astype(np.int64))
        leaf = _readonly(np.asarray([len(row) == 0 for row in children], dtype=np.bool_))
        zoom = _readonly(_zooms(nodes))
        deepest = _readonly(np.argsort(-depth, kind="stable").astype(np.int64))
        view = TreeIndexView(roots, parent, children, leaf, depth, zoom, deepest)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "index_of", index_of)
        object.__setattr__(self, "_view", view)

    def _index(self, tile: str) -> int:
        index = self.index_of.get(tile)
        if index is None:
            raise ValueError(f"tile: expected a tree node, got {tile!r}")
        return index

    def parent(self, tile: str) -> str | None:
        """Return a node's present immediate parent."""
        index = self._index(tile)
        if self._view.parent[index] < 0:
            return None
        return self.nodes[int(self._view.parent[index])]

    def children(self, tile: str) -> tuple[str, ...]:
        """Return a node's present immediate children in node order."""
        index = self._index(tile)
        return tuple(self.nodes[int(child)] for child in self._view.children[index])

    def is_leaf(self, tile: str) -> bool:
        """Return whether a node has no present children."""
        return bool(self._view.is_leaf[self._index(tile)])

    def is_root(self, tile: str) -> bool:
        """Return whether a node has no present parent."""
        return bool(self._view.parent[self._index(tile)] < 0)

    def natural_roots(self) -> tuple[str, ...]:
        """Return parentless nodes in node order."""
        return tuple(self.nodes[int(index)] for index in self._view.roots)

    def depth(self, tile: str) -> int:
        """Return the edge distance from a node to its natural root."""
        if tile not in self.index_of:
            raise ValueError(f"tile: expected a tree node, got {tile!r}")
        return int(self._view.depth[self.index_of[tile]])

    def index_view(self) -> TreeIndexView:
        """Return the immutable node-aligned topology view."""
        return self._view

    def stats(self) -> dict[str, int | float]:
        """Return compact forest topology counts."""
        branches = np.asarray([len(row) for row in self._view.children if len(row)], dtype=np.float64)
        return {
            "n_nodes": len(self.nodes),
            "n_roots": len(self._view.roots),
            "n_leaves": int(self._view.is_leaf.sum()),
            "n_edges": int((self._view.parent >= 0).sum()),
            "max_depth": int(self._view.depth.max()) if len(self.nodes) else 0,
            "mean_branching": float(branches.mean()) if len(branches) else 0.0,
        }


def tree_from_metadata(metadata: Mapping[str, object]) -> PyramidTree:
    """Build a tree using the link mode declared by cache metadata."""
    nodes = metadata.get("node_ids")
    if not isinstance(nodes, (list, tuple)):
        raise ValueError(f"node_ids: expected sequence, got {type(nodes).__name__}")
    return PyramidTree(nodes, link_mode=str(metadata.get("link_mode", "exact")))


def subtree_members(tree: PyramidTree) -> tuple[np.ndarray, ...]:
    """Return every node's subtree membership including the node itself."""
    view = tree.index_view()
    members: list[list[int]] = [[index] for index in range(len(tree.nodes))]
    for index in view.deepest_first:
        parent = int(view.parent[index])
        if parent >= 0:
            members[parent].extend(members[int(index)])
    return tuple(_readonly(np.asarray(row, dtype=np.int64)) for row in members)


def subtree_sizes(tree: PyramidTree) -> np.ndarray:
    """Return node-aligned inclusive subtree sizes."""
    sizes = np.ones(len(tree.nodes), dtype=np.int64)
    view = tree.index_view()
    for index in view.deepest_first:
        parent = int(view.parent[index])
        if parent >= 0:
            sizes[parent] += sizes[int(index)]
    return _readonly(sizes)


__all__ = [
    "PyramidTree",
    "TreeIndexView",
    "child_ids",
    "parent_id",
    "parse_tile_id",
    "subtree_members",
    "subtree_sizes",
    "tree_from_metadata",
]

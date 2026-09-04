"""Test exact quadtree topology and frozen real-cache parity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from geodive.bounds.targets import oracle_priority
from geodive.protocol import node_root_index
from geodive.tree import (
    PyramidTree,
    child_ids,
    parent_id,
    parse_tile_id,
    subtree_members,
    subtree_sizes,
    tree_from_metadata,
)

ROOT = Path(__file__).parents[2]
GOLDEN = json.loads((ROOT / "tests/fixtures/search_goldens.json").read_text())["tree"]


def _digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(b"\\0")
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


@pytest.fixture(scope="module")
def real_tree(bound_cache_stem: Path) -> PyramidTree:
    metadata = json.loads(bound_cache_stem.with_suffix(".json").read_text())
    return PyramidTree(metadata["node_ids"], link_mode=metadata["link_mode"])


def test_tile_arithmetic_and_public_parser() -> None:
    assert parse_tile_id("15_29553_20114_label") == (15, 29553, 20114)
    assert parent_id("15_29553_20114") == "14_14776_10057"
    assert parent_id("0_0_0") is None
    assert parent_id("bad") is None
    children = child_ids("12_5_7")
    assert len(children) == 4
    assert all(parent_id(child) == "12_5_7" for child in children)


def test_exact_tree_is_immutable_and_nearest_mode_is_removed() -> None:
    tree = PyramidTree(["10_0_0", "11_0_0", "11_0_1"])
    assert tree.nodes == ("10_0_0", "11_0_0", "11_0_1")
    assert tree.children("10_0_0") == ("11_0_0", "11_0_1")
    assert tree.natural_roots() == ("10_0_0",)
    assert not hasattr(tree, "link_mode")
    with pytest.raises(TypeError):
        tree.index_of["12_0_0"] = 3
    with pytest.raises(ValueError, match="link_mode"):
        PyramidTree(["13_0_0", "15_0_0"], link_mode="nearest")
    with pytest.raises(ValueError):
        tree.index_view().depth[0] = 2


@pytest.mark.parametrize(
    "node_ids",
    [
        ["0_0_0", "bad"],
        ["0_0_0", "1_0_0_a", "1_0_0_b"],
    ],
)
def test_tree_rejects_noncanonical_node_ids(node_ids: list[str]) -> None:
    with pytest.raises(ValueError, match="node_ids: expected canonical z_x_y values"):
        PyramidTree(node_ids)


def test_cache_tree_honors_declared_link_mode() -> None:
    metadata = {"node_ids": ["13_0_0", "15_0_0"], "link_mode": "nearest"}
    with pytest.raises(ValueError, match="link_mode"):
        tree_from_metadata(metadata)


@pytest.mark.parametrize("lookup", ("parent", "children", "is_leaf", "is_root"))
def test_tree_lookups_reject_unknown_nodes(lookup: str) -> None:
    tree = PyramidTree(["10_0_0"])
    with pytest.raises(ValueError) as exc_info:
        getattr(tree, lookup)("11_9_9")
    assert str(exc_info.value) == "tile: expected a tree node, got '11_9_9'"


def test_subtree_members_and_oracle_priority() -> None:
    nodes = ["10_0_0", "11_0_0", "11_0_1", "12_0_2"]
    tree = PyramidTree(nodes)
    members = subtree_members(tree)
    assert [row.tolist() for row in members] == [[0, 1, 2, 3], [1], [2, 3], [3]]
    cosine = np.asarray([[0.3, 0.5, 0.1, 1.0]], dtype=np.float32)
    np.testing.assert_array_equal(oracle_priority(cosine, tree), [[1.0, 0.5, 1.0, 1.0]])


@pytest.mark.reference
def test_real_cache_topology_matches_frozen_source_arrays(real_tree: PyramidTree) -> None:
    view = real_tree.index_view()
    sizes = subtree_sizes(real_tree)
    assert len(real_tree.nodes) == GOLDEN["n_nodes"]
    assert len(view.roots) == GOLDEN["n_roots"]
    assert int(view.is_leaf.sum()) == GOLDEN["n_leaves"]
    assert _digest(view.parent) == GOLDEN["parent_sha256"]
    assert _digest(view.roots) == GOLDEN["roots_sha256"]
    assert _digest(view.is_leaf) == GOLDEN["leaf_sha256"]
    assert _digest(view.depth) == GOLDEN["depth_sha256"]
    assert _digest(view.zoom) == GOLDEN["zoom_sha256"]
    assert _digest(sizes) == GOLDEN["subtree_size_sha256"]
    assert _digest(view.deepest_first) == GOLDEN["deepest_first_sha256"]
    assert (
        _digest(view.parent, view.roots, view.is_leaf, view.depth, view.zoom, sizes, view.deepest_first)
        == GOLDEN["topology_sha256"]
    )


@pytest.mark.reference
def test_node_root_index_uses_the_shared_tree_contract(real_tree: PyramidTree) -> None:
    roots = node_root_index(real_tree)
    assert roots.dtype == np.int64
    assert len(np.unique(roots)) == GOLDEN["n_roots"]
    np.testing.assert_array_equal(np.unique(roots), real_tree.index_view().roots)

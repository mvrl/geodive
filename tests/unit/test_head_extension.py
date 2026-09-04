"""Round-trip every registered bound head through fitting and bundle scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from geodive.bounds.bundle import (
    make_head_record,
    read_head_bundle,
    restore_head,
    write_head_bundle,
)
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.heads import HeadScorer
from geodive.bounds.registry import HEAD_SPECS
from geodive.tree import PyramidTree, subtree_members, subtree_sizes

CLASS_NAMES = {
    "sizeaware": "SizeAwareBound",
    "zoomaware": "SizeAwareBound",
    "direct_pinball": "M1cModule",
    "direct_l2": "M1cModule",
    "direct_trapezoid": "M1cModule",
    "variance_fixedk": "RungModule",
    "tdm": "TDMHead",
    "sizezoom": "SizeZoomBound",
    "cv_adaptive.bound": "M1cModule",
}


def _synthetic_fit_inputs():
    rng = np.random.default_rng(7)
    nodes = rng.normal(size=(6, 4)).astype(np.float32)
    nodes /= np.linalg.norm(nodes, axis=1, keepdims=True)
    queries = rng.normal(size=(5, 4)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    tree = PyramidTree(
        [
            "0_0_0",
            "1_0_0",
            "1_0_1",
            "0_1_0",
            "1_2_0",
            "1_2_1",
        ]
    )
    rows = {
        "anc_idx": np.asarray([0, 0, 3, 3, 0], dtype=np.int64),
        "query_idx": np.asarray([0, 1, 2, 3, 4], dtype=np.int64),
    }
    return nodes, queries, tree, rows


@pytest.mark.parametrize("name", HEAD_SPECS)
def test_registered_head_fit_bundle_restore_and_score(tmp_path: Path, name: str) -> None:
    nodes, queries, tree, rows = _synthetic_fit_inputs()
    zoom = tree.index_view().zoom
    module, _ = fit_head(
        name,
        nodes,
        queries,
        rows,
        np.ones(len(nodes), dtype=np.bool_),
        subtree_members(tree),
        base_seed=0,
        fold=0,
        tree=tree,
        node_zoom=zoom,
        options=FitOptions(epochs=1),
        head_hparams={"hidden": 8},
    )
    record = make_head_record(
        name,
        0,
        0,
        module,
        train_q=np.asarray([0, 1, 2]),
        val_q=np.asarray([3]),
        test_q=np.asarray([4]),
    )
    path = tmp_path / f"{name}.pt"
    write_head_bundle(
        path,
        [record],
        cache_identity={"n_nodes": len(nodes), "n_queries": len(queries)},
        config_identity={"head_spec": name},
        mode="error",
    )
    bundle = read_head_bundle(path)
    restored = restore_head(bundle.select(name, 0, 0))
    assert restored.state_dict().keys() == module.state_dict().keys()
    for key, value in module.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key]), key
    assert bundle.head_specs[name]["class"] == CLASS_NAMES[name]
    priority, _ = HeadScorer(
        restored,
        nodes,
        subtree_size=subtree_sizes(tree),
        node_zoom=zoom,
    ).matrices(queries)
    assert priority.dtype == np.float32
    assert priority.shape == (len(queries), len(nodes))
    assert np.isfinite(priority).all()

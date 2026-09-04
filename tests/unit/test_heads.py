"""Verify registered head math, scorers, and seeded initialization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.heads import (
    HeadScorer,
    M1cModule,
    RungModule,
    SizeAwareBound,
    SizeZoomBound,
    TDMHead,
    rung_matrices,
)
from geodive.bounds.registry import HEAD_SPECS, get_head_spec
from geodive.rng import fit_seed
from geodive.tree import PyramidTree, subtree_members

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _head_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1234)
    nodes = rng.normal(size=(6, 4)).astype(np.float32)
    nodes /= np.linalg.norm(nodes, axis=1, keepdims=True)
    queries = rng.normal(size=(3, 4)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    sizes = np.asarray([1, 2, 4, 8, 16, 32], dtype=np.float32)
    zoom = np.arange(10, 16, dtype=np.float32)
    return nodes, queries, sizes, zoom


def _goldens() -> dict[str, list[list[float]]]:
    return json.loads((FIXTURES / "head_forward_goldens.json").read_text())


def _assert_state_equal(left: torch.nn.Module, right: torch.nn.Module) -> None:
    assert left.state_dict().keys() == right.state_dict().keys()
    for key, value in left.state_dict().items():
        assert torch.equal(value, right.state_dict()[key]), key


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


def test_registry_names_and_serialized_seed_identity() -> None:
    assert "bound" not in HEAD_SPECS
    assert get_head_spec("cv_adaptive.bound").default_loss.name == "pinball"
    assert get_head_spec("variance_fixedk").seed_label == "variance_shared"
    with pytest.raises(ValueError, match="cv_adaptive.bound"):
        get_head_spec("bound")


def test_registry_fit_kwargs_match_expected_values() -> None:
    expected = {
        "sizeaware": {"n_neg": 2},
        "zoomaware": {"n_neg": 2},
        "direct_pinball": {"n_neg": 2},
        "direct_l2": {"n_neg": 2},
        "direct_trapezoid": {"n_neg": 2},
        "variance_fixedk": {"n_neg": 2},
        "tdm": {"neg_mode": "level", "n_neg": 4},
        "sizezoom": {"n_neg": 2},
        "cv_adaptive.bound": {"n_neg": 2},
    }
    assert {name: dict(spec.fit_kwargs) for name, spec in HEAD_SPECS.items()} == expected


@pytest.mark.parametrize(
    ("seed", "module", "golden"),
    [
        (11, lambda: M1cModule(4, hidden=5), "m1_priority"),
        (12, lambda: SizeAwareBound(4, hidden=5, feature="logn"), "sizeaware_priority"),
        (13, lambda: SizeAwareBound(4, hidden=5, feature="zoom"), "zoomaware_priority"),
        (15, lambda: TDMHead(4, hidden=5), "tdm_priority"),
    ],
)
def test_scalar_head_math_matches_frozen_reference(seed, module, golden) -> None:
    nodes, queries, sizes, zoom = _head_inputs()
    torch.manual_seed(seed)
    head = module()
    priority, cosine = HeadScorer(head, nodes, subtree_size=sizes, node_zoom=zoom).matrices(queries)
    expected = _goldens()
    np.testing.assert_allclose(cosine, expected["cosine"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(priority, expected[golden], atol=1e-6, rtol=0)


def test_rung_outputs_and_tdm_scores_match_expected_values() -> None:
    nodes, queries, _, _ = _head_inputs()
    torch.manual_seed(14)
    rung = RungModule(4, hidden=5)
    outputs = rung_matrices(rung, nodes, queries, [0, 1, 2], device="cpu")
    expected = _goldens()
    for actual, name in zip(outputs, ("rung_mu", "rung_sigma", "rung_logit")):
        np.testing.assert_allclose(actual, expected[name], atol=1e-6, rtol=0)
    torch.manual_seed(15)
    tdm = TDMHead(4, hidden=5)
    tdm_priority, _ = HeadScorer(tdm, nodes).matrices(queries)
    np.testing.assert_allclose(
        tdm_priority,
        expected["tdm_priority"],
        atol=1e-6,
        rtol=0,
    )


@pytest.mark.parametrize(
    "module",
    [
        M1cModule(4, 5),
        SizeAwareBound(4, 5),
        SizeZoomBound(4, 5),
        RungModule(4, 5),
        TDMHead(4, 5),
    ],
)
def test_linear_first_layer_scorer_matches_plain_path(module) -> None:
    nodes, queries, sizes, zoom = _head_inputs()
    fast = HeadScorer(module, nodes, subtree_size=sizes, node_zoom=zoom, optimized=True).matrices(
        queries, variance_scale=0.7
    )
    plain = HeadScorer(module, nodes, subtree_size=sizes, node_zoom=zoom, optimized=False).matrices(
        queries, variance_scale=0.7
    )
    np.testing.assert_allclose(fast[0], plain[0], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(fast[1], plain[1])


@pytest.mark.parametrize(
    ("name", "head_class"),
    [("sizeaware", SizeAwareBound), ("tdm", TDMHead)],
)
def test_seed_owned_reset_matches_seeded_construction(name, head_class) -> None:
    nodes, queries, tree, rows = _synthetic_fit_inputs()
    seed = fit_seed(9, 0, get_head_spec(name).seed_label)
    torch.manual_seed(seed)
    expected = head_class(4, hidden=8)
    torch.manual_seed(999)
    actual, _ = fit_head(
        name,
        nodes,
        queries,
        rows,
        np.ones(6, dtype=np.bool_),
        subtree_members(tree),
        base_seed=9,
        fold=0,
        tree=tree,
        options=FitOptions(epochs=0),
        head_hparams={"hidden": 8},
    )
    _assert_state_equal(actual, expected)


def test_sizeaware_rejects_combined_feature() -> None:
    with pytest.raises(ValueError, match="expected logn or zoom"):
        SizeAwareBound(4, feature="both")


@pytest.mark.parametrize(
    "module",
    [SizeAwareBound(4, hidden=5), SizeZoomBound(4, hidden=5)],
)
def test_structural_head_scorer_requires_size_and_zoom(module) -> None:
    nodes, _, sizes, zoom = _head_inputs()
    with pytest.raises(ValueError, match="subtree_size: expected values"):
        HeadScorer(module, nodes, node_zoom=zoom)
    with pytest.raises(ValueError, match="node_zoom: expected values"):
        HeadScorer(module, nodes, subtree_size=sizes)

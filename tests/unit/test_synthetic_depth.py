"""Test seeded synthetic-depth construction and frozen parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from geodive.comparisons.studies.synthetic_depth import (
    _priorities,
    build_tree_arrays,
    run_experiment,
    sample_forest,
    subtree_leaf_max,
)
from tests.reference_inventory import require


def _small_parameters():
    return {
        "dim": 8,
        "n_trees": 2,
        "depths": [2],
        "rho": 0.70,
        "query_mix": 0.75,
        "n_queries": 5,
        "seeds": [0],
        "calibration_seed_offset": 100,
        "budget_pcts": [50.0],
        "quantile": 0.99,
    }


def test_subtree_max_and_seeded_experiment_are_deterministic() -> None:
    tree = build_tree_arrays(2)
    rng = np.random.default_rng(4)
    embedding = sample_forest(tree, rng, n_trees=2, dim=8, rho=0.7)
    scores = np.arange(tree["n_nodes"], dtype=np.float32)[None]
    maxima = subtree_leaf_max(tree, scores)
    assert maxima[0, 0] == scores.max()
    first = run_experiment(_small_parameters())[1]
    second = run_experiment(_small_parameters())[1]
    assert first == second
    assert embedding.shape == (2, 21, 8)


def test_priorities_reject_unknown_arm() -> None:
    with pytest.raises(ValueError, match="arm: expected one of .* got 'cosineee'"):
        _priorities("cosineee", {"n_nodes": 1}, np.ones((1, 1)), {})


@pytest.mark.reference
def test_full_experiment_matches_frozen_json(reference_root: Path) -> None:
    source = require(reference_root, "synthetic_depth")
    expected = json.loads(source.read_text(encoding="utf-8"))
    parameters = {
        "dim": 256,
        "n_trees": 16,
        "depths": [3, 4, 5, 6, 7],
        "rho": 0.70,
        "query_mix": 0.75,
        "n_queries": 300,
        "seeds": [0, 1, 2],
        "calibration_seed_offset": 100,
        "budget_pcts": [2.0, 5.0, 10.0],
        "quantile": 0.99,
    }
    assert run_experiment(parameters)[1] == expected

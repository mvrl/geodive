"""Test mechanism statistics and cache-backed control parity."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from geodive.comparisons import baselines
from geodive.bounds.bundle import read_head_bundle, restore_head
from geodive.comparisons.mechanisms import (
    MechanismRequest, _levelsync_candidates, _matrix, _select_parameters,
    _validation_matrices, admissibility_statistics, evaluate,
)
from geodive.descent import load_descent_data
from geodive.protocol import site_kfold


def test_admissibility_statistics_report_coverage_and_slack() -> None:
    exact = np.asarray([[0.2, 0.5], [0.1, 0.3]], np.float32)
    fitted = np.asarray([[0.3, 0.5], [0.0, 0.5]], np.float32)
    result = admissibility_statistics(fitted, exact)
    assert result["n"] == 4
    assert result["admissible_pct"] == 75.0
    assert np.isclose(result["worst_violation"], -0.1)


def test_mechanism_smoke_emits_sidecar_and_exact_cap_references(comparison_data) -> None:
    parameters = {"head_bundle": "", "seeds": [0], "k": 2, "val_frac": 0.2,
                  "budget_pcts": [40.0], "k_values": [1], "n_boot": 10,
                  "beam_widths": [1], "attention_temperature": 0.1, "attention_level": 1,
                  "levelsync_topk": 1, "zoom_thresholds": [0.5],
                  "zoom_depth_biases": [0.3], "zoom_max_branches": 2,
                  "epochs": 1, "query_limit": 1}
    output = evaluate(MechanismRequest(
        comparison_data, None, parameters, "cpu", "mechanisms.paper",
    ))
    sidecar = output.artifacts["bound_mats"][1]
    assert {"query_fold_s0", "sizeaware_bound_s0_f0", "sizeaware_bound_s0_f1"} <= set(sidecar)
    assert sidecar["sizeaware_bound_s0_f0"].dtype == np.float16
    assert "sizeaware" in output.records.arms
    assert "sizeaware" in output.summary["metrics"]["table"]
    assert any(arm.endswith("_bestfirst") for arm in output.records.arms)
    assert {row["topk"] for row in output.summary["details"]["levelsync_selection"].values()} == {1}


def test_levelsync_candidates_preserve_validation_grid() -> None:
    candidates = _levelsync_candidates({"levelsync_topk": [1, 2, 64, 512]})
    assert candidates == ({"topk": 1}, {"topk": 2}, {"topk": 64}, {"topk": 512})


@pytest.mark.reference
def test_paper_baseline_cells_match_frozen_references(bound_cache_stem) -> None:
    config = SimpleNamespace(
        parameters={"cache": str(bound_cache_stem), "seeds": [0, 1, 2], "k": 3,
                    "val_frac": 0.2, "draw_seed": 42, "budget_pcts": [10.0],
                    "depth_levels": [1], "k_values": [1, 5, 10]},
        run=SimpleNamespace(device="cpu"),
    )
    table = baselines.evaluate(baselines.prepare(config)).summary["metrics"]["table"]
    assert [round(table["uniform"]["10.0"][f"R@{k}"], 1) for k in (1, 5, 10)] == [8.6, 9.7, 9.8]
    assert [round(table["coarse_depth"]["4.97"][f"R@{k}"], 1) for k in (1, 5, 10)] == [2.9, 3.2, 3.2]


@pytest.mark.reference
def test_exported_sizeaware_matrix_matches_frozen_source_subprocess_hash(
    bound_cache_stem, mechanism_head_bundle,
) -> None:
    data = load_descent_data(bound_cache_stem)
    bundle = read_head_bundle(mechanism_head_bundle, expected_nodes=len(data.tree.nodes),
                              expected_queries=len(data.arrays["query_emb"]))
    module = restore_head(bundle.select("sizeaware", 0, 0), device="cpu")
    request = MechanismRequest(data, bundle, {}, "cpu", "mechanisms.paper")
    matrix = _matrix(module, request, np.arange(3)).astype(np.float16)
    assert hashlib.sha256(matrix.tobytes()).hexdigest() == "21b07a0d9fccd5759acd9f9641a8604ae19d1bab27df53397a6b7b8c7dae6cb7"


@pytest.mark.reference
def test_levelsync_selection_matches_frozen_old_cpu_seed0(
    bound_cache_stem, mechanism_head_bundle,
) -> None:
    data = load_descent_data(bound_cache_stem)
    bundle = read_head_bundle(mechanism_head_bundle)
    parameters = {"levelsync_topk": [1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
                  "k_values": [1, 5, 10]}
    request = MechanismRequest(data, bundle, parameters, "cpu", "mechanisms.paper")
    expected = {0: [128, 256, 512], 1: [128, 256, 512], 2: [64, 256, 512]}
    for fold in site_kfold(data.tree, data.arrays["gt"], k=3, seed=0, val_frac=0.2):
        module = restore_head(bundle.select("sizeaware", 0, fold.index), device="cpu")
        matrices = _validation_matrices(request, fold, module)
        selected = []
        for pct in (5.0, 10.0, 25.0):
            cap = max(len(data.tree.index_view().roots) + 1,
                      int(pct * len(data.tree.nodes) / 100.0))
            selected.append(_select_parameters(
                "levelsync_topk", request, fold, cap, matrices,
            )["topk"])
        assert selected == expected[fold.index]

"""Test fixed and adaptive descent over a small synthetic forest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from geodive.bounds.bundle import read_head_bundle, restore_head
from geodive.bounds.fit import FitOptions
from geodive.descent import (
    DescentData,
    RunnerOptions,
    _score_head,
    _zoomeye_priority,
    load_descent_data,
    run_descent,
)
from geodive.records import read_canonical_records, write_canonical_records
from geodive.search import cosine_matrices
from geodive.tree import PyramidTree

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _forest() -> PyramidTree:
    nodes = []
    for root in range(6):
        nodes.extend([
            f"0_{root}_0", f"1_{2 * root}_0", f"1_{2 * root}_1",
            f"1_{2 * root + 1}_0", f"1_{2 * root + 1}_1",
        ])
    return PyramidTree(nodes)


def _data() -> DescentData:
    tree = _forest()
    rng = np.random.default_rng(2)
    nodes = rng.normal(size=(len(tree.nodes), 4)).astype(np.float32)
    nodes /= np.linalg.norm(nodes, axis=1, keepdims=True)
    targets = np.asarray([value for root in range(6) for value in (root * 5 + 1, root * 5 + 2)])
    queries = nodes[targets].copy()
    ancestors = np.asarray([root * 5 for root in range(6) for _ in range(2)])
    arrays = {
        "node_emb": nodes, "query_emb": queries, "gt": targets,
        "size_fracs": np.ones(len(queries), np.float32), "anc_idx": ancestors,
        "gap": np.ones(len(queries), np.float32), "query_idx": np.arange(len(queries)),
        "target_score": np.ones(len(queries), np.float32),
        "dzoom": np.ones(len(queries), np.int64),
    }
    return DescentData(arrays, {"dataset": "synthetic"}, tree, "synthetic")


def _fit() -> FitOptions:
    return FitOptions(epochs=1, batch_pairs=8, max_descendants=4)


def test_fixed_mode_writes_schema_and_composes_zoomeye(tmp_path: Path) -> None:
    options = RunnerOptions(
        mode="fixed", arms=("cosine", "direct_pinball", "zoomeye_b00", "oracle"),
        seeds=(0,), k=2, budget_pcts=(40.0, 70.0), n_boot=10,
        baseline_arm="cosine", record_visits=True, fit=_fit(),
    )
    result = run_descent(_data(), options)
    assert len(result.records) == 12 * 4 * 2
    assert result.records.visits is not None
    assert set(result.table) == set(options.arms)
    assert result.table["cosine"]["40.0"]["n"] == 12
    assert "MRR" in result.table["zoomeye_b00"]["70.0"]
    assert {record.arm for record in result.heads} == {"direct_pinball"}
    path = tmp_path / "records.npz"
    write_canonical_records(path, result.records)
    loaded = read_canonical_records(path)
    assert loaded.arms == options.arms
    np.testing.assert_array_equal(loaded.columns["rank"], result.records.columns["rank"])
    assert loaded.visits is not None and loaded.visits.unpack() == result.records.visits.unpack()


def test_adaptive_mode_selects_tau_on_validation() -> None:
    options = RunnerOptions(
        mode="adaptive", arms=("cosine", "sizeaware"), seeds=(0,), k=2,
        tau_grid=(0.0, 0.2), target_reach=80.0, cap_frac=0.8, n_boot=10,
        baseline_arm="cosine", record_visits=True, fit=_fit(),
    )
    result = run_descent(_data(), options)
    assert len(result.records) == 12 * 2
    assert len(result.selection) == 2 * 2
    assert all(row["tau"] in options.tau_grid for row in result.selection)
    assert np.isnan(result.records.columns["budget_pct"]).all()
    assert np.isfinite(result.records.columns["tau"]).all()
    assert result.table["sizeaware"]["mean_encode_pct"] <= 80.0
    assert result.records.visits is not None


def test_base_seed_mode_rejects_non_tdm_arms() -> None:
    options = RunnerOptions(
        mode="fixed", arms=("tdm", "cosine"), seeds=(0,), k=2,
        budget_pcts=(40.0,), n_boot=10, baseline_arm="tdm",
        fit_seed_mode="base", fit=_fit(),
    )
    with pytest.raises(ValueError, match="tdm-only base seed mode"):
        run_descent(_data(), options)


def _sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values).tobytes()).hexdigest()


@pytest.mark.reference
def test_zoomeye_priority_matches_frozen_old_path(reference_root: Path) -> None:
    golden = json.loads((FIXTURES / "zoomeye_priority_goldens.json").read_text())["seed0_fold0"]
    data = load_descent_data(reference_root / "results/bound_cache/cropmid_final_dense20k")
    bundle = read_head_bundle(
        reference_root / "results_pull/unified_2026-08-28/router_all_arms.heads.pt"
    )
    record = bundle.select("direct_pinball", 0, 0)
    queries = np.asarray(record.test_q, dtype=np.int64)
    cosine = cosine_matrices(
        data.arrays["query_emb"][queries], data.arrays["node_emb"], device="cpu"
    )
    depth = data.tree.index_view().depth.astype(np.float32)
    direct = _score_head(
        restore_head(record), data, queries, np.ones(len(depth), np.float32),
        data.tree.index_view().zoom.astype(np.float32), "cpu",
    )
    priority = _zoomeye_priority(cosine, direct, depth, 0.4)
    assert len(queries) == golden["query_count"]
    assert _sha256(queries) == golden["query_sha256"]
    assert _sha256(depth) == golden["depth_sha256"]
    assert float(depth.max()) == golden["max_depth"]
    assert _sha256(cosine) == golden["cosine_sha256"]
    assert _sha256(direct) == golden["direct_sha256"]
    assert _sha256(priority) == golden["zoomeye_b04_sha256"]

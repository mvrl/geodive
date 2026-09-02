"""Test fixed and adaptive descent over a small synthetic forest."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from geodive.bounds.fit import FitOptions
from geodive.descent import DescentData, RunnerOptions, resolve_tau_grid, run_descent, summarize_records
from geodive.records import make_canonical_records, read_canonical_records, write_canonical_records
from geodive.tree import PyramidTree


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


def test_adaptive_tau_grid_can_come_from_artifact(tmp_path: Path) -> None:
    source = tmp_path / "tau.json"
    source.write_text('{"meta": {"tau_grid": [0.2, 0.0, 0.1]}}', encoding="utf-8")
    assert resolve_tau_grid((), source) == (0.0, 0.1, 0.2)
    with np.testing.assert_raises_regex(ValueError, "tau_source: expected readable JSON"):
        resolve_tau_grid((), tmp_path / "missing.json")


def test_summary_treats_unreached_rows_as_zero_recall_and_mrr() -> None:
    columns = {
        "seed": [0, 0], "fold": [0, 0], "query": [0, 1], "site": [0, 1],
        "arm": [0, 0], "budget_pct": [10.0, 10.0], "requested_cap": [2, 2],
        "realized_cap": [2, 2], "reached": [1, 0], "rank": [2, 1],
    }
    records = make_canonical_records(("cosine",), columns)
    options = RunnerOptions(mode="fixed", arms=("cosine",), seeds=(0,), k=2,
                            budget_pcts=(10.0,), k_values=(1, 5, 50, 100),
                            baseline_arm="cosine", n_boot=10)
    table, _ = summarize_records(records, options, n_nodes=2)
    assert table["cosine"]["10.0"] == {
        "reach": 50.0, "R@1": 0.0, "R@5": 50.0, "R@50": 50.0,
        "R@100": 50.0, "MRR": 25.0, "n": 2,
    }

"""Test fixed and adaptive descent over a small synthetic forest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from geodive.bounds.bundle import read_head_bundle, restore_head
from geodive.bounds.fit import FitOptions
from geodive.cache.store import write_bound_cache
from geodive.descent import (
    DescentData,
    RunnerOptions,
    load_descent_data,
    resolve_tau_grid,
    run_descent,
    summarize_records,
)
from geodive.descent.core import _score_head
from geodive.descent.policies import zoomeye_priority
from geodive.records import (
    make_canonical_records,
    read_canonical_records,
    write_canonical_records,
)
from geodive.descent.config import load_descent_config
from geodive.descent.runner import _runner_options, _summary
from geodive.descent.search import cosine_matrices
from geodive.tree import PyramidTree
from run.descent import main

FIXTURES = Path(__file__).parents[1] / "fixtures"


def _forest() -> PyramidTree:
    nodes = []
    for root in range(6):
        nodes.extend(
            [
                f"0_{root}_0",
                f"1_{2 * root}_0",
                f"1_{2 * root}_1",
                f"1_{2 * root + 1}_0",
                f"1_{2 * root + 1}_1",
            ]
        )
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
        "node_emb": nodes,
        "query_emb": queries,
        "gt": targets,
        "size_fracs": np.ones(len(queries), np.float32),
        "anc_idx": ancestors,
        "gap": np.ones(len(queries), np.float32),
        "query_idx": np.arange(len(queries)),
        "target_score": np.ones(len(queries), np.float32),
        "dzoom": np.ones(len(queries), np.int64),
    }
    return DescentData(arrays, {"dataset": "synthetic"}, tree, "synthetic")


def _flat_data() -> DescentData:
    tree = PyramidTree([f"0_{root}_0" for root in range(6)])
    rng = np.random.default_rng(7)
    nodes = rng.normal(size=(len(tree.nodes), 4)).astype(np.float32)
    nodes /= np.linalg.norm(nodes, axis=1, keepdims=True)
    targets = np.repeat(np.arange(len(tree.nodes)), 2)
    arrays = {
        "node_emb": nodes,
        "query_emb": nodes[targets],
        "gt": targets,
        "size_fracs": np.ones(len(targets), np.float32),
        "anc_idx": targets.copy(),
        "gap": np.zeros(len(targets), np.float32),
        "query_idx": np.arange(len(targets)),
        "target_score": np.ones(len(targets), np.float32),
        "dzoom": np.zeros(len(targets), np.int64),
    }
    return DescentData(arrays, {"dataset": "flat"}, tree, "flat")


def _fit() -> FitOptions:
    return FitOptions(epochs=1, batch_pairs=8, max_descendants=4)


def test_fixed_mode_writes_schema_and_composes_zoomeye(tmp_path: Path) -> None:
    options = RunnerOptions(
        mode="fixed",
        policies=("cosine", "direct_pinball", "zoomeye_b00", "oracle"),
        seeds=(0,),
        k=2,
        budget_pcts=(40.0, 70.0),
        n_boot=10,
        baseline_policy="cosine",
        record_visits=True,
        fit=_fit(),
    )
    result = run_descent(_data(), options)
    assert len(result.records) == 12 * 4 * 2
    assert result.records.visits is not None
    assert set(result.table) == set(options.policies)
    assert result.table["cosine"]["40.0"]["n"] == 12
    assert "MRR" in result.table["zoomeye_b00"]["70.0"]
    assert {record.arm for record in result.heads} == {"direct_pinball"}
    path = tmp_path / "records.npz"
    write_canonical_records(path, result.records)
    loaded = read_canonical_records(path)
    assert loaded.arms == options.policies
    np.testing.assert_array_equal(loaded.columns["rank"], result.records.columns["rank"])
    assert loaded.visits is not None and loaded.visits.unpack() == result.records.visits.unpack()


def test_descent_cli_writes_dotted_summary_and_records(tmp_path: Path) -> None:
    data = _data()
    cache = tmp_path / "data/caches/probe"
    metadata = {
        "schema_version": 1,
        "modality": "image",
        "link_mode": "exact",
        "dataset": "synthetic",
        "encoder": "synthetic",
        "node_ids": list(data.tree.nodes),
        "categories": ["probe"] * len(data.arrays["query_emb"]),
        "n_queries": len(data.arrays["query_emb"]),
        "n_gap_rows": len(data.arrays["gap"]),
        "query_crop": {},
        "source": "synthetic",
    }
    write_bound_cache(cache, data.arrays, metadata, mode="error")
    raw = {
        "run_id": "probe",
        "preset": "probe",
        "output": str(tmp_path / "results/descent/probe.paper.json"),
        "stop_k": 1,
        "target_reach": 95.0,
        "cap_frac": 0.6,
        "k_values": [1, 5, 10],
        "n_boot": 10,
        "folds": {"k": 2, "seeds": [0], "val_frac": 0.2, "strict_nodes": True},
        "fit": {
            "epochs": 0,
            "learning_rate": 0.001,
            "batch_pairs": 8,
            "max_descendants": 4,
            "quantile": 0.99,
            "seed_mode": "labeled",
        },
        "cache": str(cache),
        "head_bundle": "",
        "mode": "fixed",
        "policies": ["cosine"],
        "budget_pcts": [40.0],
        "tau_grid": [],
        "tau_source": "",
        "baseline_policy": "cosine",
        "record_mode": "scalar",
    }
    config = tmp_path / "descent.yaml"
    config.write_text(yaml.safe_dump(raw, sort_keys=False))
    assert main(["--config", str(config)]) == 0
    summary = tmp_path / "results/descent/probe.paper.json"
    assert summary.is_file()
    payload = json.loads(summary.read_text())
    assert payload["dataset"] == "synthetic"
    assert payload["metric_schema"] == {
        "MRR_decimals": 3,
        "miss_policy": "zero",
        "unit": "percentage_points",
    }
    assert summary.with_name("probe.paper.records.npz").is_file()


def test_adaptive_mode_selects_tau_on_validation() -> None:
    options = RunnerOptions(
        mode="adaptive",
        policies=("cosine", "sizeaware"),
        seeds=(0,),
        k=2,
        tau_grid=(0.0, 0.2),
        target_reach=80.0,
        cap_frac=0.8,
        n_boot=10,
        baseline_policy="cosine",
        record_visits=True,
        fit=_fit(),
    )
    result = run_descent(_data(), options)
    assert len(result.records) == 12 * 2
    assert len(result.selection) == 2 * 2
    assert all(row["tau"] in options.tau_grid for row in result.selection)
    assert np.isnan(result.records.columns["budget_pct"]).all()
    assert np.isfinite(result.records.columns["tau"]).all()
    assert result.table["sizeaware"]["mean_encode_pct"] <= 80.0
    assert result.records.visits is not None


def test_flat_forest_has_finite_zoomeye_priority_and_valid_adaptive_cap() -> None:
    data = _flat_data()
    cosine = data.arrays["query_emb"] @ data.arrays["node_emb"].T
    direct = cosine[:, ::-1].copy()
    priority = zoomeye_priority(
        cosine,
        direct,
        data.tree.index_view().depth.astype(np.float32),
        0.4,
    )
    assert np.isfinite(priority).all()
    options = RunnerOptions(
        mode="adaptive",
        policies=("cosine",),
        seeds=(0,),
        k=2,
        tau_grid=(0.0,),
        cap_frac=0.5,
        n_boot=10,
        baseline_policy="cosine",
        record_visits=True,
    )
    result = run_descent(data, options)
    assert np.asarray(result.records.columns["realized_cap"]).tolist() == [6] * 12


def test_adaptive_tau_grid_can_come_from_artifact(tmp_path: Path) -> None:
    source = tmp_path / "tau.json"
    source.write_text('{"meta": {"tau_grid": [0.2, 0.0, 0.1]}}', encoding="utf-8")
    assert resolve_tau_grid((), source) == (0.0, 0.1, 0.2)
    with np.testing.assert_raises_regex(ValueError, "tau_source: expected readable JSON"):
        resolve_tau_grid((), tmp_path / "missing.json")


def test_adaptive_summary_reuses_the_grid_consumed_by_the_run() -> None:
    root = Path(__file__).parents[2]
    config = load_descent_config(root / "run/configs/descent_adaptive.yaml")
    result = type(
        "Result",
        (),
        {
            "table": {},
            "paired": {},
            "selection": (),
            "fit": {},
            "tau_grid": (0.3,),
        },
    )()
    summary = _summary(config, result, Path("adaptive.records.npz"), None, "synthetic")
    assert summary["dataset"] == "synthetic"
    assert summary["tau_grid"] == [0.3]


def test_configured_query_limit_reaches_runner_options(tmp_path: Path) -> None:
    root = Path(__file__).parents[2]
    raw = yaml.safe_load((root / "run/configs/descent_smoke.yaml").read_text())
    raw["query_limit"] = 1
    path = tmp_path / "descent.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    assert _runner_options(load_descent_config(path)).query_limit == 1


def test_base_seed_mode_rejects_non_tdm_policies() -> None:
    options = RunnerOptions(
        mode="fixed",
        policies=("tdm", "cosine"),
        seeds=(0,),
        k=2,
        budget_pcts=(40.0,),
        n_boot=10,
        baseline_policy="tdm",
        fit_seed_mode="base",
        fit=_fit(),
    )
    with pytest.raises(ValueError, match="tdm-only base seed mode"):
        run_descent(_data(), options)


def _sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values).tobytes()).hexdigest()


@pytest.mark.reference
def test_zoomeye_priority_matches_expected_digest(
    bound_cache_stem: Path,
    router_head_bundle: Path,
) -> None:
    golden = json.loads((FIXTURES / "zoomeye_priority_goldens.json").read_text())["seed0_fold0"]
    data = load_descent_data(bound_cache_stem)
    bundle = read_head_bundle(router_head_bundle)
    record = bundle.select("direct_pinball", 0, 0)
    queries = np.asarray(record.test_q, dtype=np.int64)
    cosine = cosine_matrices(data.arrays["query_emb"][queries], data.arrays["node_emb"], device="cpu")
    depth = data.tree.index_view().depth.astype(np.float32)
    direct = _score_head(
        restore_head(record),
        data,
        queries,
        np.ones(len(depth), np.float32),
        data.tree.index_view().zoom.astype(np.float32),
        "cpu",
    )
    priority = zoomeye_priority(cosine, direct, depth, 0.4)
    assert len(queries) == golden["query_count"]
    assert _sha256(queries) == golden["query_sha256"]
    assert _sha256(depth) == golden["depth_sha256"]
    assert float(depth.max()) == golden["max_depth"]
    assert _sha256(cosine) == golden["cosine_sha256"]
    assert _sha256(direct) == golden["direct_sha256"]
    assert _sha256(priority) == golden["zoomeye_b04_sha256"]


def test_summary_treats_unreached_rows_as_zero_recall_and_mrr() -> None:
    columns = {
        "seed": [0, 0],
        "fold": [0, 0],
        "query": [0, 1],
        "site": [0, 1],
        "arm": [0, 0],
        "budget_pct": [10.0, 10.0],
        "requested_cap": [2, 2],
        "realized_cap": [2, 2],
        "reached": [1, 0],
        "rank": [2, 1],
    }
    records = make_canonical_records(("cosine",), columns)
    options = RunnerOptions(
        mode="fixed",
        policies=("cosine",),
        seeds=(0,),
        k=2,
        budget_pcts=(10.0,),
        k_values=(1, 5, 50, 100),
        baseline_policy="cosine",
        n_boot=10,
    )
    table, _ = summarize_records(records, options, n_nodes=2)
    assert table["cosine"]["10.0"] == {
        "reach": 50.0,
        "R@1": 0.0,
        "R@5": 50.0,
        "R@50": 50.0,
        "R@100": 50.0,
        "MRR": 25.0,
        "n": 2,
    }

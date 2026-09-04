"""Test on-policy mining and continuous target updates."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from geodive.bounds.heads import M1cModule
from geodive.bounds.targets import subtree_member_rows
from geodive.comparisons import otm as otm_module
from geodive.records import make_canonical_records, empty_rows
from geodive.comparisons.otm import (
    OTMRequest,
    OnPolicyBatch,
    evaluate,
    mine_onpolicy_from_matrices,
    train_onpolicy,
)
from geodive.descent import DescentData
from geodive.protocol import site_kfold
from geodive.tree import PyramidTree


FIXTURES = Path(__file__).parents[1] / "fixtures"


def _fixed_module() -> M1cModule:
    module = M1cModule(2, hidden=3)
    module.load_state_dict(
        {
            "head.0.weight": torch.tensor([[0.1, 0.2, 0.3, 0.4], [-0.5, 0.6, 0.7, -0.8], [0.9, -1.0, 1.1, -1.2]]),
            "head.0.bias": torch.tensor([0.05, -0.15, 0.25]),
            "head.2.weight": torch.tensor([[0.2, -0.3, 0.4]]),
            "head.2.bias": torch.tensor([-0.1]),
        }
    )
    return module


def _state_hash(module: torch.nn.Module) -> str:
    combined = hashlib.sha256()
    for key, value in module.state_dict().items():
        combined.update(key.encode())
        combined.update(value.detach().cpu().numpy().tobytes())
    return combined.hexdigest()


def _platform_fingerprint() -> dict[str, str | int]:
    config = torch.__config__.show()

    def library(field: str) -> str:
        marker = f"{field}="
        return "unknown" if marker not in config else config.split(marker, 1)[1].split(",", 1)[0].strip()

    return {
        "blas": library("BLAS_INFO"),
        "lapack": library("LAPACK_INFO"),
        "machine": platform.machine(),
        "system": platform.system(),
        "torch_threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
    }


def _tree():
    children = ((1, 2), (3, 4), (5, 6), (), (), (), ())
    priority = np.asarray([[0.1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]], np.float32)
    retrieval = np.asarray([[0.1, 0.2, 0.4, 0.9, 0.3, 0.5, 0.6]], np.float32)
    return children, priority, retrieval


def test_mining_uses_nested_trajectory_support_and_exact_targets() -> None:
    children, priority, retrieval = _tree()
    batch = mine_onpolicy_from_matrices([17], priority, retrieval, [0], children, [3, 5])
    np.testing.assert_array_equal(batch.query_idx, [17])
    np.testing.assert_array_equal(batch.nodes[0], [0, 1, 2, 3, 4])
    np.testing.assert_allclose(batch.targets[0], [0.9, 0.9, 0.6, 0.9, 0.3])
    np.testing.assert_array_equal(batch.position_weight, [2, 2, 2, 1, 1])


def test_continuous_head_updates_on_mined_targets() -> None:
    class TinyBound(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.raw_delta = torch.nn.Parameter(torch.tensor(-2.0))

        def sim_upper(self, query, node):
            return (query * node).sum(-1) + torch.nn.functional.softplus(self.raw_delta)

    visits = OnPolicyBatch(
        np.asarray([0]),
        np.asarray([[0, 1, 2]], np.int32),
        np.asarray([[1.4, 0.9, 1.2]], np.float32),
        np.asarray([2.0, 1.0, 1.0]),
        (1, 3),
    )
    module = TinyBound()
    before = float(module.raw_delta.detach())
    _, metrics = train_onpolicy(
        module,
        np.asarray([[1.0], [0.2], [0.8]], np.float32),
        np.asarray([[1.0]], np.float32),
        visits,
        node_sizes=np.ones(3),
        node_zoom=np.arange(3),
        epochs=10,
        learning_rate=0.05,
        batch_pairs=32,
        quantile=0.99,
        device="cpu",
        seed=3,
    )
    assert float(module.raw_delta.detach()) != before
    assert np.isfinite(metrics["loss"])


def test_onpolicy_training_rejects_nonpositive_epochs() -> None:
    visits = OnPolicyBatch(
        np.asarray([0]),
        np.asarray([[0]], np.int32),
        np.asarray([[1.0]], np.float32),
        np.asarray([1.0]),
        (1, 1),
    )
    with pytest.raises(ValueError, match="epochs: expected positive integer, got 0"):
        train_onpolicy(
            _fixed_module(),
            np.zeros((1, 2), np.float32),
            np.zeros((1, 2), np.float32),
            visits,
            node_sizes=np.ones(1),
            node_zoom=np.zeros(1),
            epochs=0,
            learning_rate=0.01,
            batch_pairs=1,
            quantile=0.99,
            device="cpu",
            seed=0,
        )


def test_otm_scorer_and_updates_match_frozen_cpu_golden() -> None:
    torch.set_num_threads(4)
    golden = json.loads((FIXTURES / "otm_goldens.json").read_text())
    exact_platform = _platform_fingerprint() == golden["platform_fingerprint"]
    nodes = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], np.float32)
    queries = np.asarray([[0.8, 0.2], [-0.3, 0.9]], np.float32)
    tree = PyramidTree(["0_0_0", "1_0_0", "1_0_1"])
    data = DescentData({"node_emb": nodes, "query_emb": queries}, {}, tree, "golden")
    request = OTMRequest(data, None, {"query_batch": 2}, "cpu", "otm.image_fullgrid", False)
    module = _fixed_module()
    priority, retrieval, _ = otm_module._score(module, request, np.asarray([0, 1]))
    checker = np.testing.assert_array_equal if exact_platform else np.testing.assert_allclose
    checker(priority, golden["scorer"]["priority"])
    checker(retrieval, golden["scorer"]["retrieval"])
    visits = OnPolicyBatch(
        np.asarray([0, 1]),
        np.asarray([[0, 1, 2], [1, 2, 0]], np.int32),
        np.asarray([[1.4, 0.9, 1.2], [1.3, 1.1, 0.7]], np.float32),
        np.asarray([2.0, 1.0, 1.0], np.float32),
        (1, 3),
    )
    fold = SimpleNamespace(seed=0, index=0)
    for expected in golden["updates"]:
        seed = otm_module._update_seed(fold, expected["round"])
        module, metrics = train_onpolicy(
            module,
            nodes,
            queries,
            visits,
            node_sizes=np.ones(3),
            node_zoom=np.arange(3),
            epochs=4,
            learning_rate=0.01,
            batch_pairs=8,
            quantile=0.99,
            device="cpu",
            seed=seed,
        )
        if exact_platform:
            assert metrics == expected["metrics"]
            assert _state_hash(module) == expected["state_sha256"]
        else:
            for key, value in expected["metrics"].items():
                if isinstance(value, str):
                    assert metrics[key] == value
                else:
                    assert metrics[key] == pytest.approx(value, abs=1e-5)


def test_warm_fit_uses_outer_seed(monkeypatch, comparison_data) -> None:
    captured = {}

    def fake_fit(*args, **kwargs):
        captured.update(kwargs)
        return _fixed_module(), {}

    fold = site_kfold(comparison_data.tree, comparison_data.arrays["gt"], k=2, seed=7)[0]
    parameters = {"epochs": 1, "learning_rate": 0.001, "batch_pairs": 8, "max_descendants": 4, "quantile": 0.99}
    request = OTMRequest(
        comparison_data,
        None,
        parameters,
        "cpu",
        "otm.image_fullgrid",
        False,
    )
    monkeypatch.setattr(otm_module, "fit_head", fake_fit)
    otm_module._warm_module(
        request,
        fold,
        "direct_pinball",
        subtree_member_rows(comparison_data.tree),
    )
    assert captured["options"].seed_override == 7
    assert otm_module._update_seed(SimpleNamespace(seed=2, index=1), 3) == 2103


@pytest.mark.reference
def test_real_cache_warm_fit_and_mining_match_cpu_golden(bound_cache_stem) -> None:
    torch.set_num_threads(4)
    golden = json.loads((FIXTURES / "otm_goldens.json").read_text())
    data = otm_module.load_descent_data(bound_cache_stem)
    fold = site_kfold(data.tree, data.arrays["gt"], k=3, seed=0, val_frac=0.2)[0]
    parameters = {
        "epochs": 400,
        "learning_rate": 0.001,
        "batch_pairs": 2048,
        "max_descendants": 24,
        "quantile": 0.99,
        "query_batch": 128,
    }
    request = OTMRequest(data, None, parameters, "cpu", "otm.image_fullgrid", False)
    module, metrics = otm_module._warm_module(
        request,
        fold,
        "direct_pinball",
        subtree_member_rows(data.tree),
    )
    expected = golden["real_cache"]
    exact_platform = _platform_fingerprint() == golden["platform_fingerprint"]
    if exact_platform:
        assert metrics == expected["warm_fit"]["metrics"]
        assert _state_hash(module) == expected["warm_fit"]["state_sha256"]
    else:
        for key, value in expected["warm_fit"]["metrics"].items():
            assert metrics[key] == pytest.approx(value, abs=0.005)
    roots, children, n_train = otm_module._training_forest(data, fold)
    budgets = otm_module._budgets(n_train, [0.015, 0.02, 0.03, 0.05, 0.1, 0.25, 0.4, 0.6], len(roots))
    batch = otm_module._mine_onpolicy(
        request,
        module,
        fold.split.train_q[:128],
        roots,
        children,
        budgets,
    )
    if exact_platform:
        assert hashlib.sha256(batch.nodes.tobytes()).hexdigest() == expected["mine128"]["nodes_sha256"]
        assert hashlib.sha256(batch.targets.tobytes()).hexdigest() == expected["mine128"]["targets_sha256"]
        assert hashlib.sha256(batch.position_weight.tobytes()).hexdigest() == expected["mine128"]["weight_sha256"]
    else:
        assert batch.nodes.shape == batch.targets.shape == (128, max(budgets))
        assert np.isfinite(batch.targets).all()


def _record_hash(columns, arm_index: int) -> tuple[int, str]:
    mask = np.asarray(columns["arm"]) == arm_index
    stacked = np.column_stack(
        [np.asarray(columns[name])[mask] for name in ("seed", "query", "site", "arm", "budget_pct", "reached", "rank")]
    )
    return int(mask.sum()), hashlib.sha256(stacked.tobytes()).hexdigest()


@pytest.mark.reference
@pytest.mark.slow
def test_full_fold_records_match_frozen_cpu_golden(bound_cache_stem) -> None:
    torch.set_num_threads(4)
    golden = json.loads((FIXTURES / "otm_goldens.json").read_text())
    expected = golden["real_cache"]["fold0_records"]
    data = otm_module.load_descent_data(bound_cache_stem)
    parameters = {
        "baseline_head_bundle": "",
        "seeds": [0],
        "k": 3,
        "val_frac": 0.2,
        "rounds": 3,
        "budget_fracs": [0.015, 0.02, 0.03, 0.05, 0.1, 0.25, 0.4, 0.6],
        "k_values": [1, 5, 10],
        "epochs": 400,
        "onpolicy_epochs": 150,
        "quantile": 0.99,
        "learning_rate": 0.001,
        "batch_pairs": 2048,
        "max_descendants": 24,
        "query_batch": 128,
        "query_limit": None,
    }
    request = OTMRequest(data, None, parameters, "cpu", "otm.image_fullgrid", False)
    fold = site_kfold(data.tree, data.arrays["gt"], k=3, seed=0, val_frac=0.2, strict_nodes=True)[0]
    arms = tuple(f"otm_r{index}" for index in range(4))
    rows, visits, fit, checkpoints = empty_rows(), [], {}, {}
    otm_module._run_fold(
        request,
        fold,
        rows,
        visits,
        arms,
        subtree_member_rows(data.tree),
        fit,
        checkpoints,
        {"scorer_seconds": [], "selection_seconds": []},
    )
    columns = make_canonical_records(arms, rows, visits).columns
    exact_platform = _platform_fingerprint() == golden["platform_fingerprint"]
    for index, arm in enumerate(arms):
        rows_seen, digest = _record_hash(columns, index)
        assert rows_seen == expected["rows_per_arm"]
        if exact_platform:
            assert digest == expected["sha256"][arm]


def test_timed_preset_preserves_record_identity(comparison_data) -> None:
    parameters = {
        "baseline_head_bundle": "",
        "seeds": [0],
        "k": 2,
        "val_frac": 0.2,
        "rounds": 1,
        "budget_fracs": [0.4],
        "k_values": [1],
        "epochs": 1,
        "onpolicy_epochs": 1,
        "quantile": 0.99,
        "learning_rate": 0.001,
        "batch_pairs": 8,
        "max_descendants": 4,
        "query_batch": 4,
        "query_limit": 2,
    }
    timed = evaluate(
        OTMRequest(
            comparison_data,
            None,
            parameters,
            "cpu",
            "otm.image_fullgrid",
            True,
        )
    )
    plain = evaluate(
        OTMRequest(
            comparison_data,
            None,
            parameters,
            "cpu",
            "otm.image_fullgrid",
            False,
        )
    )
    assert len(timed.records.columns["scorer_seconds"]) == len(timed.records)
    assert len(timed.records.columns["selection_seconds"]) == len(timed.records)
    assert timed.summary["details"]["timed"] is True
    assert timed.summary["details"]["fit_seed"] == "outer"
    assert timed.summary["details"]["update_seed"] == "outer_fold_round"
    assert timed.records.arms == plain.records.arms
    for name, values in plain.records.columns.items():
        np.testing.assert_array_equal(timed.records.columns[name], values)

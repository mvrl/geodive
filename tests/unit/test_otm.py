"""Test on-policy mining and continuous target updates."""

from __future__ import annotations

import numpy as np
import torch

from geodive.comparisons.otm import (
    OTMRequest, OnPolicyBatch, evaluate, mine_onpolicy_from_matrices, train_onpolicy,
)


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
            super().__init__(); self.raw_delta = torch.nn.Parameter(torch.tensor(-2.0))

        def sim_upper(self, query, node):
            return (query * node).sum(-1) + torch.nn.functional.softplus(self.raw_delta)

    visits = OnPolicyBatch(
        np.asarray([0]), np.asarray([[0, 1, 2]], np.int32),
        np.asarray([[1.4, 0.9, 1.2]], np.float32), np.asarray([2.0, 1.0, 1.0]), (1, 3),
    )
    module = TinyBound(); before = float(module.raw_delta.detach())
    _, metrics = train_onpolicy(
        module, np.asarray([[1.0], [0.2], [0.8]], np.float32), np.asarray([[1.0]], np.float32),
        visits, node_sizes=np.ones(3), node_zoom=np.arange(3), epochs=10,
        learning_rate=0.05, batch_pairs=32, quantile=0.99, device="cpu", seed=3,
    )
    assert float(module.raw_delta.detach()) != before
    assert np.isfinite(metrics["loss"])


def test_timed_preset_preserves_record_identity(comparison_data) -> None:
    parameters = {"baseline_head_bundle": "", "seeds": [0], "k": 2, "val_frac": 0.2,
                  "rounds": 1, "budget_fracs": [0.4], "k_values": [1], "epochs": 1,
                  "onpolicy_epochs": 1, "quantile": 0.99, "learning_rate": 0.001,
                  "batch_pairs": 8, "max_descendants": 4, "query_batch": 4,
                  "n_boot": 10, "query_limit": 2}
    timed = evaluate(OTMRequest(
        comparison_data, None, parameters, "cpu", "otm.image_fullgrid", True,
    ))
    plain = evaluate(OTMRequest(
        comparison_data, None, parameters, "cpu", "otm.image_fullgrid", False,
    ))
    assert len(timed.records.columns["scorer_seconds"]) == len(timed.records)
    assert len(timed.records.columns["selection_seconds"]) == len(timed.records)
    assert timed.summary["details"]["timed"] is True
    assert timed.records.arms == plain.records.arms
    for name, values in plain.records.columns.items():
        np.testing.assert_array_equal(timed.records.columns[name], values)

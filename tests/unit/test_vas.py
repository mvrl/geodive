"""Test the reduced flat-action VAS protocol."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from geodive.comparisons.vas import (
    VASPolicy,
    VASRequest,
    budget_plan,
    build_action_space,
    evaluate,
    greedy_rollout,
    reinforce_batch_update,
    train_policy,
)
from geodive.tree import PyramidTree


def _fixture():
    tree = PyramidTree(["0_0_0", "0_1_0", "1_0_0", "1_1_0", "1_2_0", "1_3_0"])
    query = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], np.float32)
    retrieval = np.asarray([[0.1, 0.2, 0.9, 0.3, 0.4, 0.2], [0.1, 0.2, 0.2, 0.3, 0.4, 0.95]], np.float32)
    return build_action_space(tree), query, retrieval, np.asarray([2, 5])


def test_target_rewards_and_all_node_budget_accounting() -> None:
    space, _, retrieval, targets = _fixture()
    assert space.nodes.tolist() == list(range(6))
    assert budget_plan(6, 6, [0.5, 2.0 / 3.0]) == ((3, 4), (50.0, 66.7))


def test_rollout_is_unique_and_policy_update_has_signal() -> None:
    space, query, retrieval, targets = _fixture()
    torch.manual_seed(0)
    policy = VASPolicy(4, key_dim=4, hidden=8)
    chosen = greedy_rollout(
        policy,
        query,
        retrieval,
        targets,
        space,
        total_budget=4,
        reward_kind="target",
        device="cpu",
    )
    assert chosen.shape == (2, 4)
    assert all(len(np.unique(row)) == 4 for row in chosen)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-2)
    metrics = reinforce_batch_update(
        policy,
        optimizer,
        query,
        retrieval,
        targets,
        space,
        steps=2,
        reward_kind="similarity",
        gamma=0.01,
        device="cpu",
    )
    assert np.isfinite(metrics["loss"])
    assert metrics["grad_norm"] > 0
    with pytest.raises(ValueError, match="reward_kind: expected target or similarity"):
        reinforce_batch_update(
            policy,
            optimizer,
            query,
            retrieval,
            targets,
            space,
            steps=1,
            reward_kind="dense",
            gamma=0.01,
            device="cpu",
        )


def test_policy_training_rejects_empty_split_and_nonpositive_epochs() -> None:
    space, query, retrieval, targets = _fixture()
    parameters = {
        "epochs": 1,
        "learning_rate": 0.001,
        "batch_queries": 1,
        "train_horizon": 2,
        "reward": "target",
        "gamma": 0.01,
    }
    policy = VASPolicy(4, key_dim=4, hidden=8)
    with pytest.raises(ValueError, match="query_indices: expected non-empty training split, got 0"):
        train_policy(policy, query, retrieval, targets, [], space, parameters=parameters, device="cpu", seed=0)
    with pytest.raises(ValueError, match="epochs: expected positive integer, got 0"):
        train_policy(
            policy, query, retrieval, targets, [0], space, parameters={**parameters, "epochs": 0}, device="cpu", seed=0
        )


def test_timed_preset_preserves_record_identity(comparison_data) -> None:
    parameters = {
        "seeds": [0],
        "k": 2,
        "val_frac": 0.2,
        "budget_fracs": [0.4],
        "k_values": [1],
        "epochs": 1,
        "baseline_epochs": 1,
        "reward": "target",
        "learning_rate": 0.001,
        "gamma": 0.01,
        "key_dim": 4,
        "hidden": 8,
        "batch_queries": 2,
        "query_batch": 1,
        "train_horizon": 2,
        "query_limit": 2,
    }
    timed = evaluate(VASRequest(comparison_data, parameters, "cpu", True))
    plain = evaluate(VASRequest(comparison_data, parameters, "cpu", False))
    assert timed.records.arms == ("vas_flat_leaf", "sizeaware")
    assert len(timed.records.columns["decision_seconds"]) == len(timed.records)
    assert np.all(timed.records.columns["decision_seconds"] > 0.0)
    assert timed.summary["details"]["timed"] is True
    assert timed.records.arms == plain.records.arms
    for name, values in plain.records.columns.items():
        np.testing.assert_array_equal(timed.records.columns[name], values)

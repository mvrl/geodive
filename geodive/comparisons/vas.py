"""Train and evaluate the flat-action visual active search comparison."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.heads import HeadScorer
from geodive.bounds.targets import subtree_member_rows
from geodive.comparisons.spec import ComparisonSpec, comparison_output
from geodive.descent import DescentData, load_descent_data
from geodive.protocol import Fold, site_kfold
from geodive.records import append_visit, make_canonical_records, empty_rows
from geodive.descent.search import bestfirst_order, cosine_matrices
from geodive.tree import parse_tile_id, subtree_sizes


@dataclass(frozen=True)
class ActionSpace:
    """Store independently charged gallery actions and fixed positions."""

    nodes: np.ndarray
    positions: np.ndarray

    @property
    def n_actions(self) -> int:
        """Return the number of available actions."""
        return len(self.nodes)


@dataclass(frozen=True)
class VASRequest:
    """Hold one resolved flat-action protocol."""

    data: DescentData
    parameters: Mapping[str, Any]
    device: str
    timed: bool


def _tile_center(tile: str) -> tuple[float, float]:
    parts = str(tile).split("_")
    parsed = parse_tile_id(tile)
    if len(parts) != 3 or parsed is None:
        raise ValueError(f"tile: expected z_x_y, got {tile!r}")
    zoom, x, y = parsed
    scale = float(2**zoom)
    return (x + 0.5) / scale, (y + 0.5) / scale


def build_action_space(tree: Any, node_mask: np.ndarray | None = None) -> ActionSpace:
    """Build the all-node flat action space without a root floor."""
    mask = np.ones(len(tree.nodes), dtype=np.bool_) if node_mask is None else np.asarray(node_mask, dtype=np.bool_)
    if mask.shape != (len(tree.nodes),):
        raise ValueError(f"node_mask: expected shape ({len(tree.nodes)},), got {mask.shape}")
    nodes = np.flatnonzero(mask).astype(np.int64)
    if not len(nodes):
        raise ValueError("node_mask: expected at least one action, got empty")
    centers = np.asarray([_tile_center(tree.nodes[int(node)]) for node in nodes], dtype=np.float32)
    return ActionSpace(nodes, 2.0 * centers - 1.0)


def budget_plan(n_nodes: int, n_actions: int, fractions: Sequence[float]) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Resolve unique flat-action counts and realized percentages."""
    if n_nodes <= 0 or n_actions <= 0:
        raise ValueError(f"sizes: expected positive node and action counts, got {n_nodes} and {n_actions}")
    if not fractions or any(not 0.0 < float(value) <= 1.0 for value in fractions):
        raise ValueError(f"fractions: expected values in (0, 1], got {fractions}")
    budgets = tuple(sorted(set(max(1, int(float(value) * n_nodes)) for value in fractions)))
    if budgets[-1] > n_actions:
        raise ValueError(f"budget: expected at most {n_actions}, got {budgets[-1]}")
    return budgets, tuple(round(100.0 * value / n_nodes, 1) for value in budgets)


class VASPolicy(nn.Module):
    """Score flat actions from query, position, and observed history."""

    def __init__(self, query_dim: int, key_dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.query_dim, self.key_dim, self.hidden = int(query_dim), int(key_dim), int(hidden)
        self.query_proj = nn.Linear(self.query_dim, self.key_dim)
        self.position_proj = nn.Sequential(nn.Linear(2, self.hidden), nn.ReLU(), nn.Linear(self.hidden, self.key_dim))
        self.history_proj = nn.Sequential(nn.Linear(7, self.hidden), nn.ReLU(), nn.Linear(self.hidden, self.key_dim))

    @staticmethod
    def init_state(batch: int, device: torch.device) -> dict[str, torch.Tensor]:
        """Create an empty observed-outcome state."""
        zero = torch.zeros(batch, dtype=torch.float32, device=device)
        return {
            "count": zero.clone(),
            "sum": zero.clone(),
            "max": zero.clone(),
            "last": zero.clone(),
            "last_pos": torch.zeros((batch, 2), dtype=torch.float32, device=device),
        }

    def static_scores(self, query: torch.Tensor, position_keys: torch.Tensor) -> torch.Tensor:
        """Return query-position scores for every action."""
        return self.query_proj(query) @ position_keys.T / math.sqrt(self.key_dim)

    def history_scores(self, keys, state, denominator: float, remaining):
        """Return action scores conditioned on observed history."""
        count = state["count"] / max(float(denominator), 1.0)
        mean = torch.where(state["count"] > 0, state["sum"] / state["count"].clamp(min=1.0), 0.0)
        maximum = torch.where(state["count"] > 0, state["max"], 0.0)
        features = torch.cat(
            (torch.stack((count, mean, maximum, state["last"]), -1), state["last_pos"], remaining[:, None]), -1
        )
        return self.history_proj(features) @ keys.T / math.sqrt(self.key_dim)


def _update_state(state, outcome, position):
    count = state["count"]
    maximum = torch.where(count > 0, torch.maximum(state["max"], outcome), outcome)
    return {"count": count + 1.0, "sum": state["sum"] + outcome, "max": maximum, "last": outcome, "last_pos": position}


def _reward(retrieval, targets, actions, kind):
    rows = torch.arange(len(actions), device=actions.device)
    if kind == "target":
        return (actions == targets).float()
    if kind == "similarity":
        return retrieval[rows, actions]
    raise ValueError(f"reward_kind: expected target or similarity, got {kind}")


def reinforce_batch_update(
    policy: VASPolicy,
    optimizer: torch.optim.Optimizer,
    query_emb: np.ndarray,
    retrieval: np.ndarray,
    targets: Sequence[int],
    space: ActionSpace,
    *,
    steps: int,
    reward_kind: str,
    gamma: float,
    device: str,
) -> dict[str, float]:
    """Apply one sampled no-repeat policy-gradient update."""
    selected_device = torch.device(device)
    query = torch.as_tensor(np.asarray(query_emb, np.float32), device=selected_device)
    matrix = torch.as_tensor(np.asarray(retrieval, np.float32), device=selected_device)
    target = torch.as_tensor(np.asarray(targets, np.int64), device=selected_device)
    positions = torch.as_tensor(space.positions, device=selected_device)
    action_nodes = torch.as_tensor(space.nodes, device=selected_device)
    keys, state = policy.position_proj(positions), policy.init_state(len(query), selected_device)
    static = policy.static_scores(query, keys)
    available = torch.ones((len(query), space.n_actions), dtype=torch.bool, device=selected_device)
    rows, log_prob, advantage = torch.arange(len(query), device=selected_device), [], []
    rewards, controls = [], []
    for step in range(int(steps)):
        remaining = torch.full((len(query),), (steps - step) / steps, device=selected_device)
        distribution = torch.distributions.Categorical(
            logits=(static + policy.history_scores(keys, state, steps, remaining)).masked_fill(~available, -torch.inf)
        )
        selected = distribution.sample()
        action = action_nodes[selected]
        random_action = action_nodes[torch.randint(space.n_actions, (len(query),), device=selected_device)]
        reward, control = (
            _reward(matrix, target, action, reward_kind),
            _reward(matrix, target, random_action, reward_kind),
        )
        log_prob.append(distribution.log_prob(selected))
        advantage.append((reward - control).detach())
        rewards.append(reward.detach())
        controls.append(control.detach())
        available = available.clone()
        available[rows, selected] = False
        outcome = torch.where(reward > 0.5, 1.0, -1.0) if reward_kind == "target" else reward.clamp(-1.0, 1.0)
        state = _update_state(state, outcome.detach(), positions[selected])
    running = torch.zeros(len(query), device=selected_device)
    losses = []
    for probability, delta in zip(reversed(log_prob), reversed(advantage)):
        running = delta + float(gamma) * running
        losses.append(-probability * running)
    loss = torch.stack(losses).mean()
    optimizer.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
    optimizer.step()
    return {
        "loss": float(loss.detach().cpu()),
        "grad_norm": float(norm),
        "mean_reward": float(torch.stack(rewards).mean().cpu()),
        "mean_random_reward": float(torch.stack(controls).mean().cpu()),
        "steps": int(steps),
        "batch_queries": len(query),
    }


def train_policy(
    policy: VASPolicy,
    query_emb: np.ndarray,
    retrieval: np.ndarray,
    targets: np.ndarray,
    query_indices: Sequence[int],
    space: ActionSpace,
    *,
    parameters: Mapping[str, Any],
    device: str,
    seed: int,
) -> tuple[VASPolicy, dict[str, float]]:
    """Fit a policy on train-query and train-node support only."""
    query_ids = np.asarray(query_indices, dtype=np.int64)
    epochs = int(parameters["epochs"])
    if not len(query_ids):
        raise ValueError("query_indices: expected non-empty training split, got 0")
    if epochs <= 0:
        raise ValueError(f"epochs: expected positive integer, got {epochs}")
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    policy = policy.to(device).train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(parameters["learning_rate"]))
    metrics = []
    for _ in range(epochs):
        order = query_ids.copy()
        rng.shuffle(order)
        for start in range(0, len(order), int(parameters["batch_queries"])):
            batch = order[start : start + int(parameters["batch_queries"])]
            upper = min(int(parameters["train_horizon"]), space.n_actions)
            steps = int(rng.integers(max(1, math.ceil(upper / 2)), upper + 1))
            metrics.append(
                reinforce_batch_update(
                    policy,
                    optimizer,
                    query_emb[batch],
                    retrieval[batch],
                    targets[batch],
                    space,
                    steps=steps,
                    reward_kind=parameters["reward"],
                    gamma=parameters["gamma"],
                    device=device,
                )
            )
    policy.eval()
    return policy, {
        "loss": float(np.mean([row["loss"] for row in metrics])),
        "grad_norm": float(np.mean([row["grad_norm"] for row in metrics])),
        "mean_reward": float(np.mean([row["mean_reward"] for row in metrics])),
        "mean_random_reward": float(np.mean([row["mean_random_reward"] for row in metrics])),
        "mean_steps": float(np.mean([row["steps"] for row in metrics])),
        "updates": len(metrics),
        "n_queries": len(query_ids),
        "epochs": int(parameters["epochs"]),
    }


@torch.no_grad()
def greedy_rollout(
    policy: VASPolicy,
    query_emb: np.ndarray,
    retrieval: np.ndarray,
    targets: Sequence[int],
    space: ActionSpace,
    *,
    total_budget: int,
    reward_kind: str,
    device: str,
) -> np.ndarray:
    """Greedily select exactly the requested number of flat actions."""
    selected_device = torch.device(device)
    query = torch.as_tensor(np.asarray(query_emb, np.float32), device=selected_device)
    matrix = torch.as_tensor(np.asarray(retrieval, np.float32), device=selected_device)
    target = torch.as_tensor(np.asarray(targets, np.int64), device=selected_device)
    positions = torch.as_tensor(space.positions, device=selected_device)
    action_nodes = torch.as_tensor(space.nodes, device=selected_device)
    keys, state = policy.position_proj(positions), policy.init_state(len(query), selected_device)
    static = policy.static_scores(query, keys)
    available = torch.ones((len(query), space.n_actions), dtype=torch.bool, device=selected_device)
    chosen = torch.empty((len(query), int(total_budget)), dtype=torch.long, device=selected_device)
    rows = torch.arange(len(query), device=selected_device)
    for step in range(int(total_budget)):
        remaining = torch.full((len(query),), (total_budget - step) / total_budget, device=selected_device)
        scores = static + policy.history_scores(keys, state, total_budget, remaining)
        selected = scores.masked_fill(~available, -torch.inf).argmax(-1)
        action = action_nodes[selected]
        chosen[:, step] = action
        available = available.clone()
        available[rows, selected] = False
        reward = _reward(matrix, target, action, reward_kind)
        outcome = torch.where(reward > 0.5, 1.0, -1.0) if reward_kind == "target" else reward.clamp(-1.0, 1.0)
        state = _update_state(state, outcome, positions[selected])
    return chosen.cpu().numpy()


def prepare(config: Any) -> VASRequest:
    """Load the cache for the selected VAS preset."""
    return VASRequest(load_descent_data(config.parameters["cache"]), config.parameters, config.device, config.timed)


def _training_rows(data: DescentData, fold: Fold) -> dict[str, np.ndarray]:
    mask = np.zeros(len(data.arrays["query_emb"]), dtype=np.bool_)
    mask[fold.split.train_q] = True
    take = mask[np.asarray(data.arrays["query_idx"], dtype=np.int64)]
    return {key: np.asarray(data.arrays[key])[take] for key in ("anc_idx", "gap", "query_idx", "target_score", "dzoom")}


def _baseline(request: VASRequest, fold: Fold, members):
    options = FitOptions(epochs=request.parameters["baseline_epochs"])
    return fit_head(
        "sizeaware",
        request.data.arrays["node_emb"],
        request.data.arrays["query_emb"],
        _training_rows(request.data, fold),
        fold.split.train_node_mask,
        members,
        base_seed=fold.seed,
        fold=fold.index,
        tree=request.data.tree,
        node_zoom=request.data.tree.index_view().zoom.astype(np.float32),
        options=options,
        device=request.device,
    )


def _batched_rollout(policy, request, retrieval, targets, queries, space, budget):
    parameters = request.parameters
    choices, seconds = [], []
    for start in range(0, len(queries), int(parameters["query_batch"])):
        batch = queries[start : start + int(parameters["query_batch"])]
        started = time.perf_counter()
        chosen = greedy_rollout(
            policy,
            request.data.arrays["query_emb"][batch],
            retrieval[batch],
            targets[batch],
            space,
            total_budget=budget,
            reward_kind=parameters["reward"],
            device=request.device,
        )
        elapsed = (time.perf_counter() - started) / max(len(batch), 1)
        choices.append(chosen)
        seconds.extend([elapsed] * len(batch))
    result = np.concatenate(choices, axis=0)
    if result.shape != (len(queries), budget):
        raise AssertionError(f"rollout: expected shape {(len(queries), budget)}, got {result.shape}")
    return result, np.asarray(seconds, dtype=np.float64)


def _run_fold(request, fold, retrieval, rows, visits, fit, checkpoints, members, full_space):
    data, parameters = request.data, request.parameters
    train_q = np.asarray(fold.split.train_q, dtype=np.int64)
    test_q = np.asarray(fold.split.test_q, dtype=np.int64)
    if parameters["query_limit"] is not None:
        train_q = train_q[: int(parameters["query_limit"])]
        test_q = test_q[: int(parameters["query_limit"])]
    train_space = build_action_space(data.tree, fold.split.train_node_mask)
    torch.manual_seed(fold.seed * 1000 + fold.index)
    policy = VASPolicy(data.arrays["query_emb"].shape[1], parameters["key_dim"], parameters["hidden"])
    policy, policy_fit = train_policy(
        policy,
        data.arrays["query_emb"],
        retrieval,
        data.arrays["gt"],
        train_q,
        train_space,
        parameters=parameters,
        device=request.device,
        seed=fold.seed * 1000 + fold.index,
    )
    baseline, baseline_fit = _baseline(request, fold, members)
    scorer = HeadScorer(
        baseline,
        data.arrays["node_emb"],
        subtree_size=subtree_sizes(data.tree).astype(np.float32),
        node_zoom=data.tree.index_view().zoom.astype(np.float32),
        device=request.device,
    )
    baseline_priority, _ = scorer.matrices(data.arrays["query_emb"][test_q])
    budgets, pcts = budget_plan(len(data.tree.nodes), full_space.n_actions, parameters["budget_fracs"])
    roots, children = data.tree.index_view().roots, data.tree.index_view().children
    for budget, pct in zip(budgets, pcts):
        chosen, seconds = _batched_rollout(
            policy,
            request,
            retrieval,
            data.arrays["gt"],
            test_q,
            full_space,
            budget,
        )
        for local, query in enumerate(test_q):
            target = int(data.arrays["gt"][query])
            site = int(fold.split.node_root[target])
            baseline_started = time.perf_counter()
            baseline_visit = bestfirst_order(roots, children, baseline_priority[local], budget)
            baseline_seconds = time.perf_counter() - baseline_started
            for arm, selected in ((0, chosen[local]), (1, baseline_visit)):
                append_visit(
                    rows,
                    seed=fold.seed,
                    fold=fold.index,
                    query=int(query),
                    site=site,
                    arm=arm,
                    budget_pct=pct,
                    requested_cap=budget,
                    visited=selected,
                    retrieval=retrieval[query],
                    target=target,
                )
                visits.append(selected)
                if request.timed:
                    rows["decision_seconds"].append(float(seconds[local]) if arm == 0 else baseline_seconds)
    fit["vas_flat_leaf"].append({"seed": fold.seed, "fold": fold.index, **policy_fit})
    fit["sizeaware"].append({"seed": fold.seed, "fold": fold.index, **baseline_fit})
    checkpoints[f"s{fold.seed}f{fold.index}"] = {
        "hparams": {"query_dim": policy.query_dim, "key_dim": policy.key_dim, "hidden": policy.hidden},
        "state_dict": {key: value.detach().cpu() for key, value in policy.state_dict().items()},
    }


def evaluate(request: VASRequest):
    """Run flat-action policy training and matched size-aware descent."""
    data, parameters = request.data, request.parameters
    retrieval = cosine_matrices(
        data.arrays["query_emb"], data.arrays["node_emb"], device=request.device, batch_size=parameters["query_batch"]
    )
    rows, visits = empty_rows(), []
    if request.timed:
        rows["decision_seconds"] = []
    fit, checkpoints = {"vas_flat_leaf": [], "sizeaware": []}, {}
    members, full_space = subtree_member_rows(data.tree), build_action_space(data.tree)
    for seed in parameters["seeds"]:
        for fold in site_kfold(
            data.tree,
            data.arrays["gt"],
            k=parameters["k"],
            seed=seed,
            val_frac=parameters["val_frac"],
            strict_nodes=True,
        ):
            _run_fold(request, fold, retrieval, rows, visits, fit, checkpoints, members, full_space)
    records = make_canonical_records(("vas_flat_leaf", "sizeaware"), rows, visits)
    artifacts = {"checkpoint": ("torch", {"schema_version": 1, "cells": checkpoints})}
    details = {
        "action_space": "all_nodes_flat",
        "root_floor": 0,
        "reward": parameters["reward"],
        "timed": request.timed,
        "timing_identity_columns": list(empty_rows()),
    }
    return comparison_output(
        records,
        preset="vas.paper_fullgrid",
        dataset=str(data.metadata.get("dataset", "")),
        k_values=parameters["k_values"],
        fit=fit,
        details=details,
        artifacts=artifacts,
    )


PRESETS = (ComparisonSpec("vas.paper_fullgrid", "fit_seed", "flat_action", prepare, evaluate),)


__all__ = [
    "ActionSpace",
    "PRESETS",
    "VASPolicy",
    "budget_plan",
    "build_action_space",
    "greedy_rollout",
    "reinforce_batch_update",
    "train_policy",
]

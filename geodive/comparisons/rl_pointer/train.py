"""Create oracle demonstrations and train behavior-cloned policies."""

from __future__ import annotations

import heapq
from collections.abc import Mapping
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from geodive.comparisons.rl_pointer.features import (
    FeatureBuilder,
    FeatureScaler,
    RawFeatures,
    SearchEnvironment,
    SearchSnapshot,
    TreeSpec,
    derived_seed,
    fit_scaler,
)
from geodive.comparisons.rl_pointer.model import POINTWISE_FEATURE_DIM, PointwiseControl, PointerPolicy
from geodive.comparisons.rl_pointer.recipe import DEFAULT_RECIPE, PointerRecipe, validate_tie_threshold
from geodive.config import validate_positive_integer


@dataclass(frozen=True)
class FeatureBank:
    """Store aligned cosine, location, and scale matrices."""

    cosine: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray

    def __post_init__(self) -> None:
        shape = np.asarray(self.cosine).shape
        if len(shape) != 2 or np.asarray(self.mu).shape != shape or np.asarray(self.sigma).shape != shape:
            raise ValueError(f"feature_bank: expected three aligned [Q,N] arrays, got {shape}")


@dataclass(frozen=True)
class OracleTrace:
    """Store actions and materialized nodes for one maximal oracle trace."""

    actions: np.ndarray
    used_before: np.ndarray
    visited: np.ndarray
    budget: int


@dataclass(frozen=True)
class PointerExample:
    """Store one ragged frontier decision and exact target action set."""

    query_row: int
    snapshot: SearchSnapshot
    action: int
    budget: int
    budget_pct: int
    argmax_actions: tuple[int, ...]


def oracle_subtree_values(cosine: np.ndarray, tree: TreeSpec) -> np.ndarray:
    """Max-pool cosine over each inclusive subtree."""
    values = np.asarray(cosine, dtype=np.float32).copy()
    if values.shape != (tree.n_nodes,):
        raise ValueError(f"cosine: expected shape ({tree.n_nodes},), got {values.shape}")
    for node in tree.postorder:
        children = tree.children[int(node)]
        if children:
            values[node] = max(float(values[node]), max(float(values[child]) for child in children))
    return values


def oracle_trace(tree: TreeSpec, cosine: np.ndarray, budget: int, values: np.ndarray | None = None) -> OracleTrace:
    """Generate the deterministic exact-subtree-max action trace."""
    priority = oracle_subtree_values(cosine, tree) if values is None else np.asarray(values, np.float32)
    limit = min(int(budget), tree.n_nodes)
    if priority.shape != (tree.n_nodes,) or limit < len(tree.roots):
        raise ValueError(f"trace: expected priority[{tree.n_nodes}] and budget at least {len(tree.roots)}, got invalid")
    visited, seen = tree.roots.astype(int).tolist(), set(tree.roots.astype(int).tolist())
    heap = [(-float(priority[root]), int(root)) for root in tree.roots if tree.children[int(root)]]
    heapq.heapify(heap)
    actions, used = [], []
    while heap and len(visited) < limit:
        _, action = heapq.heappop(heap)
        actions.append(action)
        used.append(len(visited))
        for child in tree.children[action]:
            if len(visited) >= limit:
                break
            if child in seen:
                raise RuntimeError(f"child: expected unseen node, got {child}")
            seen.add(child)
            visited.append(child)
            if tree.children[child]:
                heapq.heappush(heap, (-float(priority[child]), child))
    return OracleTrace(np.asarray(actions, np.int64), np.asarray(used, np.int64), np.asarray(visited, np.int64), limit)


def sample_progress_steps(
    trace: OracleTrace,
    *,
    n_nodes: int,
    n_roots: int,
    rng: np.random.Generator,
    per_bin: int | None = None,
    recipe: PointerRecipe = DEFAULT_RECIPE,
) -> np.ndarray:
    """Sample a bounded number of states in each progress interval."""
    per_bin = recipe.states_per_bin if per_bin is None else per_bin
    validate_positive_integer("parameters.states_per_bin", per_bin)
    caps = [int((pct / 100.0) * n_nodes) for pct in recipe.budget_pcts]
    masks = (
        (trace.used_before >= n_roots) & (trace.used_before < caps[0]),
        (trace.used_before >= caps[0]) & (trace.used_before < caps[1]),
        (trace.used_before >= caps[1]) & (trace.used_before < caps[2]),
    )
    selected = []
    for mask in masks:
        candidates = np.flatnonzero(mask)
        if len(candidates) > per_bin:
            candidates = np.sort(rng.choice(candidates, per_bin, replace=False))
        selected.append(candidates)
    return np.sort(np.concatenate(selected)).astype(np.int64)


def demonstrations_from_trace(
    tree: TreeSpec,
    cosine: np.ndarray,
    trace: OracleTrace,
    *,
    query_row: int,
    rng: np.random.Generator,
    values: np.ndarray | None = None,
    per_bin: int | None = None,
    recipe: PointerRecipe = DEFAULT_RECIPE,
) -> list[PointerExample]:
    """Replay retained oracle states once for every still-live budget."""
    wanted = set(
        sample_progress_steps(
            trace, n_nodes=tree.n_nodes, n_roots=len(tree.roots), rng=rng, per_bin=per_bin, recipe=recipe
        ).tolist()
    )
    caps = {pct: int(pct * tree.n_nodes / 100.0) for pct in recipe.budget_pcts}
    priority = oracle_subtree_values(cosine, tree) if values is None else np.asarray(values, np.float32)
    if priority.shape != (tree.n_nodes,):
        raise ValueError(f"values: expected shape ({tree.n_nodes},), got {priority.shape}")
    environment = SearchEnvironment(tree, cosine, trace.budget, max_depth=recipe.max_depth)
    examples = []
    for step, action in enumerate(trace.actions):
        if step in wanted:
            snapshot = environment.snapshot()
            frontier_values = priority[snapshot.frontier]
            best = float(frontier_values.max())
            actions = tuple(
                int(node) for node, value in zip(snapshot.frontier, frontier_values) if float(value) == best
            )
            if int(action) != min(actions):
                raise AssertionError("action: expected canonical exact argmax, got mismatch")
            for pct, cap in caps.items():
                if snapshot.used < cap:
                    examples.append(PointerExample(query_row, snapshot, int(action), cap, pct, actions))
        environment.expand(int(action))
    if not np.array_equal(environment.visit_order, trace.visited):
        raise AssertionError("trace: expected exact replay, got drift")
    return examples


def build_demonstrations(
    tree: TreeSpec,
    bank: FeatureBank,
    *,
    seed: int,
    per_bin: int | None = None,
    recipe: PointerRecipe = DEFAULT_RECIPE,
) -> list[PointerExample]:
    """Build maximal oracle traces and sampled demonstrations for one split."""
    return build_oracle_demonstrations(tree, bank, seed=seed, per_bin=per_bin, recipe=recipe)[1]


def build_oracle_demonstrations(
    tree: TreeSpec,
    bank: FeatureBank,
    *,
    seed: int,
    per_bin: int | None = None,
    recipe: PointerRecipe = DEFAULT_RECIPE,
) -> tuple[np.ndarray, list[PointerExample]]:
    """Build oracle values and demonstrations with the query-specific RNG stream."""
    oracle = np.empty_like(bank.cosine, dtype=np.float32)
    examples = []
    maximum = int((recipe.oracle_horizon_pct / 100.0) * tree.n_nodes)
    for query in range(len(bank.cosine)):
        values = oracle_subtree_values(bank.cosine[query], tree)
        oracle[query] = values
        trace = oracle_trace(tree, bank.cosine[query], maximum, values)
        rng = np.random.default_rng(derived_seed(seed, query, "oracle-demo"))
        examples.extend(
            demonstrations_from_trace(
                tree, bank.cosine[query], trace, query_row=query, rng=rng, values=values, per_bin=per_bin, recipe=recipe
            )
        )
    return oracle, examples


def raw_features(examples, bank: FeatureBank, builder: FeatureBuilder) -> Iterable[RawFeatures]:
    """Yield raw features in demonstration order."""
    for example in examples:
        yield builder.raw(
            example.snapshot,
            bank.cosine[example.query_row],
            bank.mu[example.query_row],
            bank.sigma[example.query_row],
            budget=example.budget,
            budget_pct=example.budget_pct,
        )


def fit_training_scaler(
    examples,
    bank: FeatureBank,
    builder: FeatureBuilder,
) -> tuple[FeatureScaler, dict[str, object]]:
    """Fit standardization only from training demonstrations."""
    if not examples:
        raise ValueError("examples: expected training demonstrations, got 0")
    scaler = fit_scaler(raw_features(examples, bank, builder))
    return scaler, scaler.clip_rates(raw_features(examples, bank, builder))


CANONICAL_TARGET_RULE = "canonical_smaller_node_index"
UNIFORM_TARGET_RULE = "uniform_over_exact_argmax_set"


def target_rule_from_prevalence(
    prevalence: float, *, threshold: float = DEFAULT_RECIPE.tie_prevalence_threshold
) -> str:
    """Map measured exact-V* tie prevalence to the canonical or tie-uniform target rule."""
    validate_tie_threshold(threshold)
    return UNIFORM_TARGET_RULE if float(prevalence) > threshold else CANONICAL_TARGET_RULE


def tie_statistics(
    examples: Sequence[PointerExample],
    *,
    threshold: float = DEFAULT_RECIPE.tie_prevalence_threshold,
) -> dict[str, object]:
    """Measure exact-V* ties over unique retained oracle prefixes."""
    unique: dict[tuple[int, int, tuple[int, ...]], PointerExample] = {}
    for example in examples:
        key = (
            int(example.query_row),
            int(example.snapshot.used),
            tuple(int(value) for value in example.snapshot.frontier),
        )
        unique.setdefault(key, example)
    tied = sum(len(example.argmax_actions) > 1 for example in unique.values())
    states = len(unique)
    prevalence = float(tied / max(states, 1))
    target_rule = target_rule_from_prevalence(prevalence, threshold=threshold)
    return {
        "unique_prefix_states": int(states),
        "tied_prefix_states": int(tied),
        "prevalence": prevalence,
        "threshold": threshold,
        "use_uniform_argmax_targets": target_rule == UNIFORM_TARGET_RULE,
    }


def oracle_target_distributions(examples, width: int, *, use_tie_targets: bool) -> np.ndarray:
    """Build canonical or tie-uniform action targets."""
    target = np.zeros((len(examples), int(width)), dtype=np.float32)
    for row, example in enumerate(examples):
        actions = example.argmax_actions if use_tie_targets else (example.action,)
        positions = [int(np.flatnonzero(example.snapshot.frontier == action)[0]) for action in actions]
        target[row, positions] = 1.0 / len(positions)
    return target


def materialize_batch(examples, bank, builder, scaler, device):
    """Pad ragged frontier features into one Torch batch."""
    if not examples:
        raise ValueError("examples: expected non-empty batch, got empty")
    width = max(len(example.snapshot.frontier) for example in examples)
    node = np.zeros((len(examples), width, 9), dtype=np.float32)
    state = np.empty((len(examples), 29), dtype=np.float32)
    mask = np.zeros((len(examples), width), dtype=np.bool_)
    for row, example in enumerate(examples):
        raw = builder.raw(
            example.snapshot,
            bank.cosine[example.query_row],
            bank.mu[example.query_row],
            bank.sigma[example.query_row],
            budget=example.budget,
            budget_pct=example.budget_pct,
        )
        scaled = scaler.transform(raw)
        count = len(scaled.node)
        node[row, :count], state[row], mask[row, :count] = scaled.node, scaled.state, True
    return (
        torch.as_tensor(node, device=device),
        torch.as_tensor(state, device=device),
        torch.as_tensor(mask, device=device),
    )


def _loss(model, examples, bank, builder, scaler, device, use_tie, pointwise):
    node, state, mask = materialize_batch(examples, bank, builder, scaler, device)
    logits = model(node[..., :POINTWISE_FEATURE_DIM], mask) if pointwise else model.forward_logits(node, state, mask)
    target = torch.as_tensor(
        oracle_target_distributions(examples, logits.shape[1], use_tie_targets=use_tie),
        device=device,
        dtype=logits.dtype,
    )
    log_prob = torch.log_softmax(logits, 1).masked_fill(target == 0, 0.0)
    return -(target * log_prob).sum(1), logits


PROGRESS_BINS = ("roots_to_5", "5_to_10", "10_to_25")


def _progress_bin(example: PointerExample, n_nodes: int, budget_pcts=DEFAULT_RECIPE.budget_pcts) -> str:
    used = int(example.snapshot.used)
    if used < int((budget_pcts[0] / 100.0) * int(n_nodes)):
        return PROGRESS_BINS[0]
    if used < int((budget_pcts[1] / 100.0) * int(n_nodes)):
        return PROGRESS_BINS[1]
    return PROGRESS_BINS[2]


def _nll_by_progress_bin(
    examples, losses, n_nodes: int, budget_pcts=DEFAULT_RECIPE.budget_pcts
) -> dict[str, dict[str, float]]:
    values = np.asarray(losses, dtype=np.float64)
    if values.shape != (len(examples),):
        raise ValueError(f"losses: expected shape ({len(examples)},), got {values.shape}")
    output = {}
    for name in PROGRESS_BINS:
        take = np.asarray([_progress_bin(example, n_nodes, budget_pcts) == name for example in examples])
        output[name] = {
            "n_states": int(take.sum()),
            "nll": float(values[take].mean()) if take.any() else float("nan"),
        }
    return output


@torch.no_grad()
def evaluate_bc(
    model,
    examples,
    bank,
    oracle_values,
    builder,
    scaler,
    *,
    device,
    microbatch_states=32,
    use_tie_targets=False,
    pointwise=False,
):
    """Measure action NLL and exact-target agreement."""
    if not examples:
        raise ValueError("examples: expected non-empty evaluation states, got 0")
    model.eval()
    total_nll = total_right = total_regret = 0.0
    state_losses, count = [], 0
    for start in range(0, len(examples), int(microbatch_states)):
        batch = examples[start : start + int(microbatch_states)]
        loss, logits = _loss(model, batch, bank, builder, scaler, device, use_tie_targets, pointwise)
        total_nll += float(loss.sum().item())
        state_losses.extend(loss.cpu().tolist())
        for example, prediction in zip(batch, logits.argmax(1).cpu().numpy()):
            action = int(example.snapshot.frontier[int(prediction)])
            allowed = set(example.argmax_actions if use_tie_targets else (example.action,))
            total_right += float(action in allowed)
            values = oracle_values[int(example.query_row)]
            total_regret += max(0.0, float(values[int(example.action)] - values[action]))
        count += len(batch)
    return {
        "nll": total_nll / count,
        "top1_agreement": total_right / count,
        "oracle_value_regret": total_regret / count,
        "n_states": count,
        "nll_by_progress_bin": _nll_by_progress_bin(
            examples, state_losses, builder.tree.n_nodes, builder.recipe.budget_pcts
        ),
    }


def _state_dict_cpu(model) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_bc(
    model,
    train_examples,
    val_examples,
    train_bank,
    val_bank,
    val_oracle_values,
    builder,
    scaler,
    *,
    device,
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
    microbatch_states: int,
    learning_rate: float,
    weight_decay: float,
    use_tie_targets: bool,
    pointwise: bool = False,
) -> dict[str, Any]:
    """Train by action NLL with validation selection and early stopping."""
    if int(max_epochs) <= 0:
        raise ValueError(f"max_epochs: expected positive integer, got {max_epochs}")
    if not train_examples or not val_examples:
        raise ValueError(
            f"examples: expected non-empty train and validation states, "
            f"got {len(train_examples)} and {len(val_examples)}"
        )
    torch.manual_seed(int(seed))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    rng, indices = np.random.default_rng(int(seed)), np.arange(len(train_examples))
    best, best_state, bad, history = float("inf"), _state_dict_cpu(model), 0, []
    for epoch in range(int(max_epochs)):
        model.train()
        rng.shuffle(indices)
        total = 0.0
        for logical_start in range(0, len(indices), int(batch_size)):
            logical = indices[logical_start : logical_start + int(batch_size)]
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(logical), int(microbatch_states)):
                examples = [train_examples[int(index)] for index in logical[start : start + int(microbatch_states)]]
                loss, _ = _loss(model, examples, train_bank, builder, scaler, device, use_tie_targets, pointwise)
                (loss.sum() / max(len(logical), 1)).backward()
                total += float(loss.sum().detach().cpu())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        metrics = evaluate_bc(
            model,
            val_examples,
            val_bank,
            val_oracle_values,
            builder,
            scaler,
            device=device,
            microbatch_states=microbatch_states,
            use_tie_targets=use_tie_targets,
            pointwise=pointwise,
        )
        history.append({"epoch": epoch + 1, "train_nll": total / len(train_examples), **metrics})
        if metrics["nll"] < best - 1e-8:
            best, best_state, bad = metrics["nll"], _state_dict_cpu(model), 0
        else:
            bad += 1
            if bad >= int(patience):
                break
    model.load_state_dict(best_state)
    selected = evaluate_bc(
        model,
        val_examples,
        val_bank,
        val_oracle_values,
        builder,
        scaler,
        device=device,
        microbatch_states=microbatch_states,
        use_tie_targets=use_tie_targets,
        pointwise=pointwise,
    )
    return {
        "epochs": len(history),
        "selected_by": "val_mean_oracle_action_nll",
        "target_rule": UNIFORM_TARGET_RULE if use_tie_targets else CANONICAL_TARGET_RULE,
        "selected": selected,
        "history": history,
    }


def train_pointer_and_control(
    train_examples,
    val_examples,
    train_bank,
    val_bank,
    val_oracle_values,
    builder,
    scaler,
    *,
    parameters,
    device,
    seeds: Mapping[str, int],
    ties,
):
    """Train the pointer and pointwise control on identical states and labels."""
    common = dict(
        device=device,
        seed=seeds["bc_shuffle"],
        max_epochs=parameters["bc_epochs"],
        patience=parameters["patience"],
        batch_size=parameters["batch_size"],
        microbatch_states=parameters["microbatch_states"],
        learning_rate=parameters["learning_rate"],
        weight_decay=parameters["weight_decay"],
        use_tie_targets=bool(ties["use_uniform_argmax_targets"]),
    )
    torch.manual_seed(int(seeds["policy_init"]))
    pointer = PointerPolicy(hidden=parameters["hidden"], dropout=parameters["dropout"])
    torch.manual_seed(int(seeds["control_init"]))
    control = PointwiseControl(hidden=parameters["hidden"], dropout=parameters["dropout"])
    pointer_fit = train_bc(
        pointer, train_examples, val_examples, train_bank, val_bank, val_oracle_values, builder, scaler, **common
    )
    control_fit = train_bc(
        control,
        train_examples,
        val_examples,
        train_bank,
        val_bank,
        val_oracle_values,
        builder,
        scaler,
        pointwise=True,
        **common,
    )
    return pointer, control, {"pointer": pointer_fit, "pointwise": control_fit}


__all__ = [
    "CANONICAL_TARGET_RULE",
    "FeatureBank",
    "OracleTrace",
    "PointerExample",
    "UNIFORM_TARGET_RULE",
    "build_demonstrations",
    "build_oracle_demonstrations",
    "demonstrations_from_trace",
    "evaluate_bc",
    "fit_training_scaler",
    "materialize_batch",
    "oracle_subtree_values",
    "oracle_trace",
    "oracle_target_distributions",
    "sample_progress_steps",
    "target_rule_from_prevalence",
    "tie_statistics",
    "train_bc",
    "train_pointer_and_control",
]

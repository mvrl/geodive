"""Run behavior-cloned pointer and pointwise-control comparison cells."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from geodive.bounds.bundle import HeadBundle, read_head_bundle, restore_head
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.heads import rung_matrices
from geodive.bounds.targets import subtree_member_rows
from geodive.comparisons.spec import ComparisonSpec, comparison_output
from geodive.comparisons.rl_pointer.features import (
    FeatureBuilder,
    SearchEnvironment,
    TreeSpec,
    derived_seed,
)
from geodive.comparisons.rl_pointer.recipe import PointerRecipe
from geodive.comparisons.rl_pointer.train import (
    CANONICAL_TARGET_RULE,
    UNIFORM_TARGET_RULE,
    FeatureBank,
    build_oracle_demonstrations,
    fit_training_scaler,
    tie_statistics,
    train_pointer_and_control,
)
from geodive.descent import DescentData, load_descent_data
from geodive.protocol import Fold, site_kfold
from geodive.records import append_visit, make_canonical_records, empty_rows


@dataclass(frozen=True)
class PointerRequest:
    """Hold one resolved pointer experiment."""

    data: DescentData
    bundle: HeadBundle | None
    parameters: Mapping[str, Any]
    device: str
    preset: str


def prepare(config: Any) -> PointerRequest:
    """Load the cache and optional variance-head bundle."""
    parameters = config.parameters
    PointerRecipe.from_parameters(parameters)
    data = load_descent_data(parameters["cache"])
    source = str(parameters["head_bundle"])
    bundle = (
        None
        if not source
        else read_head_bundle(
            source,
            expected_nodes=len(data.tree.nodes),
            expected_queries=len(data.arrays["query_emb"]),
        )
    )
    if bundle is not None and bundle.cache_identity.get("identity") != data.identity:
        raise ValueError(
            f"head_bundle.cache_identity: expected {data.identity}, got {bundle.cache_identity.get('identity')}"
        )
    return PointerRequest(data, bundle, parameters, config.device, config.preset)


def _training_rows(data: DescentData, query_ids: np.ndarray) -> dict[str, np.ndarray]:
    mask = np.zeros(len(data.arrays["query_emb"]), dtype=np.bool_)
    mask[query_ids] = True
    keep = mask[np.asarray(data.arrays["query_idx"], dtype=np.int64)]
    return {key: np.asarray(data.arrays[key])[keep] for key in ("anc_idx", "gap", "query_idx", "target_score", "dzoom")}


def policy_query_split(
    query_ids: Sequence[int],
    target_instances: Sequence[int],
    val_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split policy queries without leaking target-instance groups."""
    ids, targets = np.asarray(query_ids, np.int64), np.asarray(target_instances, np.int64)
    if ids.ndim != 1 or len(ids) < 2:
        raise ValueError(f"query_ids: expected at least two values, got {len(ids)}")
    if not 0.0 < float(val_frac) < 1.0:
        raise ValueError(f"val_frac: expected value in (0, 1), got {val_frac}")
    groups = np.unique(targets[ids])
    if len(groups) < 2:
        raise ValueError(f"target groups: expected at least two values, got {len(groups)}")
    shuffled = groups.copy()
    np.random.default_rng(int(seed)).shuffle(shuffled)
    n_val = min(len(groups) - 1, max(1, int(round(float(val_frac) * len(groups)))))
    is_val = np.isin(targets[ids], shuffled[:n_val])
    train, val = np.sort(ids[~is_val]), np.sort(ids[is_val])
    if np.intersect1d(targets[train], targets[val]).size:
        raise AssertionError("target groups: expected disjoint split, got overlap")
    return train.astype(np.int64), val.astype(np.int64)


def _limit(query_ids: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    values = np.asarray(query_ids, dtype=np.int64)
    if limit is None or len(values) <= int(limit):
        return values
    return np.sort(np.random.default_rng(int(seed)).choice(values, int(limit), replace=False))


def _rung_head(request: PointerRequest, fold: Fold, train_q: np.ndarray, members):
    if request.bundle is not None and "variance_fixedk" not in request.bundle.head_specs:
        raise ValueError(f"head_bundle.head_specs: expected 'variance_fixedk', got {sorted(request.bundle.head_specs)}")
    if request.bundle is not None:
        record = request.bundle.select("variance_fixedk", fold.seed, fold.index)
        for name in ("train_q", "val_q", "test_q"):
            actual = np.asarray(getattr(record, name), dtype=np.int64)
            expected = np.asarray(getattr(fold.split, name), dtype=np.int64)
            if not np.array_equal(actual, expected):
                raise ValueError(f"head.{name}: expected fold {fold.index} partition, got mismatch")
        return restore_head(record, device=request.device), {"loaded": True}
    head_seed = derived_seed(fold.seed, fold.index, "head")
    torch.manual_seed(head_seed)
    options = FitOptions(epochs=request.parameters["head_epochs"], seed_override=head_seed)
    return fit_head(
        "variance_fixedk",
        request.data.arrays["node_emb"],
        request.data.arrays["query_emb"],
        _training_rows(request.data, train_q),
        fold.split.train_node_mask,
        members,
        base_seed=fold.seed,
        fold=fold.index,
        tree=request.data.tree,
        node_zoom=request.data.tree.index_view().zoom.astype(np.float32),
        options=options,
        device=request.device,
    )


def _feature_bank(request: PointerRequest, module, tree: TreeSpec, query_ids: np.ndarray) -> FeatureBank:
    data = request.data
    nodes = np.asarray(data.arrays["node_emb"])[tree.node_ids].astype(np.float32, copy=False)
    queries = np.asarray(data.arrays["query_emb"])[query_ids].astype(np.float32, copy=False)
    with torch.no_grad():
        node_tensor = torch.as_tensor(nodes, device=request.device)
        query_tensor = torch.as_tensor(queries, device=request.device)
        cosine = (query_tensor @ node_tensor.T).cpu().numpy().astype(np.float32)
    indices = np.arange(len(queries), dtype=np.int64)
    mu, sigma, _ = rung_matrices(module, nodes, queries, indices, device=request.device)
    return FeatureBank(cosine, np.asarray(mu, np.float32), np.asarray(sigma, np.float32))


def _rollout_pointer(policy, tree, bank, row, builder, scaler, pct, device):
    cosine = bank.cosine[row]
    cap = int(float(pct) * tree.n_nodes / 100.0)
    environment = SearchEnvironment(tree, cosine, cap, max_depth=builder.recipe.max_depth)
    policy.eval()
    with torch.no_grad():
        while not environment.done:
            snapshot = environment.snapshot()
            raw = builder.raw(snapshot, cosine, bank.mu[row], bank.sigma[row], budget=cap, budget_pct=pct)
            scaled = scaler.transform(raw)
            node = torch.as_tensor(scaled.node[None], device=device)
            state = torch.as_tensor(scaled.state[None], device=device)
            mask = torch.ones((1, len(scaled.node)), dtype=torch.bool, device=device)
            action = int(snapshot.frontier[int(policy.forward_logits(node, state, mask).argmax(1).item())])
            environment.expand(action)
    return np.asarray(environment.visit_order, dtype=np.int64)


def _control_priority(control, bank, row, builder, scaler, device):
    raw = builder.pointwise_raw(bank.cosine[row], bank.mu[row], bank.sigma[row])
    features = np.clip((raw - scaler.node_mean[:7]) / scaler.node_scale[:7], -scaler.clip, scaler.clip)
    with torch.no_grad():
        return control(torch.as_tensor(features, dtype=torch.float32, device=device)).cpu().numpy()


def _rollout_static(tree, cosine, priority, pct):
    cap = int(float(pct) * tree.n_nodes / 100.0)
    environment = SearchEnvironment(tree, cosine, cap)
    while not environment.done:
        snapshot = environment.snapshot()
        action = min(snapshot.frontier.tolist(), key=lambda node: (-float(priority[node]), int(node)))
        environment.expand(action)
    return np.asarray(environment.visit_order, dtype=np.int64)


def _append_test_rows(rows, visits, request, fold, tree, bank, queries, policy, control, builder, scaler):
    parameters, targets = request.parameters, np.asarray(request.data.arrays["gt"], dtype=np.int64)
    recipe = PointerRecipe.from_parameters(parameters)
    for local, query in enumerate(queries):
        tree.local_indices([targets[query]])
        priority = _control_priority(control, bank, local, builder, scaler, request.device)
        for pct in recipe.budget_pcts:
            pointer_visit = _rollout_pointer(policy, tree, bank, local, builder, scaler, pct, request.device)
            control_visit = _rollout_static(tree, bank.cosine[local], priority, pct)
            site = int(fold.split.node_root[targets[query]])
            cap = int(float(pct) * tree.n_nodes / 100.0)
            for arm, selected in ((0, pointer_visit), (1, control_visit)):
                global_visit = tree.node_ids[selected]
                append_visit(
                    rows,
                    seed=fold.seed,
                    fold=fold.index,
                    query=int(query),
                    site=site,
                    arm=arm,
                    budget_pct=float(pct),
                    requested_cap=cap,
                    visited=global_visit,
                    retrieval=bank.cosine[local],
                    target=int(targets[query]),
                )
                visits.append(global_visit)


def _checkpoint_cell(module, policy, control, scaler, train_q, val_q, test_q, ties):
    return {
        "variance_head": {key: value.detach().cpu() for key, value in module.state_dict().items()},
        "pointer": {key: value.detach().cpu() for key, value in policy.state_dict().items()},
        "pointwise": {key: value.detach().cpu() for key, value in control.state_dict().items()},
        "scaler": {
            "node_mean": scaler.node_mean,
            "node_scale": scaler.node_scale,
            "state_mean": scaler.state_mean,
            "state_scale": scaler.state_scale,
        },
        "splits": {"train_q": train_q, "val_q": val_q, "test_q": test_q},
        "exact_vstar_ties": dict(ties),
    }


def _selected_cell(parameters: Mapping[str, Any], seed: int, fold: int) -> bool:
    return f"s{seed}f{fold}" in set(parameters["cells"])


def _run_cell(request, fold, full_tree, members, rows, visits, fits, checkpoints):
    parameters = request.parameters
    recipe = PointerRecipe.from_parameters(parameters)
    streams = {
        name: derived_seed(fold.seed, fold.index, name)
        for name in ("head", "policy_init", "state_sampler", "environment", "bc_shuffle", "rf_action")
    }
    streams["control_init"] = derived_seed(fold.seed, fold.index, "control-init")
    split_seed = derived_seed(fold.seed, fold.index, "policy-query-split")
    instances = np.arange(len(request.data.arrays["gt"]), dtype=np.int64)
    train_q, val_q = policy_query_split(
        fold.split.train_q,
        instances,
        parameters["policy_val_frac"],
        split_seed,
    )
    train_q = _limit(train_q, parameters["query_limit"], derived_seed(fold.seed, fold.index, "train-limit"))
    val_q = _limit(val_q, parameters["query_limit"], derived_seed(fold.seed, fold.index, "val-limit"))
    test_q = _limit(fold.split.test_q, parameters["query_limit"], derived_seed(fold.seed, fold.index, "test-limit"))
    train_tree = full_tree.induced_subforest(fold.split.train_node_mask)
    train_builder = FeatureBuilder(train_tree, recipe=recipe)
    module, head_fit = _rung_head(request, fold, train_q, members)
    train_bank, val_bank = (
        _feature_bank(request, module, train_tree, train_q),
        _feature_bank(request, module, train_tree, val_q),
    )
    _, train_examples = build_oracle_demonstrations(
        train_tree,
        train_bank,
        seed=streams["state_sampler"],
        per_bin=recipe.states_per_bin,
        recipe=recipe,
    )
    val_seed = derived_seed(streams["state_sampler"], fold.index, "val")
    val_oracle, val_examples = build_oracle_demonstrations(
        train_tree,
        val_bank,
        seed=val_seed,
        per_bin=recipe.states_per_bin,
        recipe=recipe,
    )
    scaler, clip_rates = fit_training_scaler(train_examples, train_bank, train_builder)
    ties = tie_statistics(train_examples, threshold=recipe.tie_prevalence_threshold)
    policy, control, policy_fit = train_pointer_and_control(
        train_examples,
        val_examples,
        train_bank,
        val_bank,
        val_oracle,
        train_builder,
        scaler,
        parameters=parameters,
        device=request.device,
        seeds=streams,
        ties=ties,
    )
    test_bank = _feature_bank(request, module, full_tree, test_q)
    _append_test_rows(
        rows,
        visits,
        request,
        fold,
        full_tree,
        test_bank,
        test_q,
        policy,
        control,
        FeatureBuilder(full_tree, recipe=recipe),
        scaler,
    )
    key = f"s{fold.seed}f{fold.index}"
    fits[key] = {
        "head": head_fit,
        "exact_vstar_ties": ties,
        "feature_clip_rates": clip_rates,
        **policy_fit,
    }
    checkpoints[key] = _checkpoint_cell(
        module,
        policy,
        control,
        scaler,
        train_q,
        val_q,
        test_q,
        ties,
    )


def evaluate(request: PointerRequest):
    """Train and evaluate only the configured seed-fold cells."""
    data, parameters = request.data, request.parameters
    recipe = PointerRecipe.from_parameters(parameters)
    rows, visits, fits, checkpoints = empty_rows(), [], {}, {}
    full_tree, members = TreeSpec.from_pyramid_tree(data.tree), subtree_member_rows(data.tree)
    for seed in parameters["seeds"]:
        folds = site_kfold(
            data.tree,
            data.arrays["gt"],
            k=parameters["k"],
            seed=seed,
            val_frac=parameters["val_frac"],
            strict_nodes=True,
        )
        for fold in folds:
            if _selected_cell(parameters, seed, fold.index):
                _run_cell(request, fold, full_tree, members, rows, visits, fits, checkpoints)
    records = make_canonical_records(("rl_pointer_bc", "rl_pointer_ctrl"), rows, visits)
    checkpoint = {
        "schema_version": 1,
        "models": {"pointer": "PointerPolicy", "control": "PointwiseControl"},
        "cells": checkpoints,
    }
    details = {
        "training": "behavior_cloning",
        "reinforce": False,
        "cells": list(parameters["cells"]),
        "feature_widths": {"node": 9, "state": 29, "pointwise": 7},
        "tie_target_protocol": {
            "source": "measured_train_exact_vstar_tie_prevalence",
            "threshold": recipe.tie_prevalence_threshold,
            "below_or_equal_threshold": CANONICAL_TARGET_RULE,
            "above_threshold": UNIFORM_TARGET_RULE,
        },
    }
    return comparison_output(
        records,
        preset=request.preset,
        dataset=str(data.metadata.get("dataset", "")),
        k_values=parameters["k_values"],
        fit=fits,
        details=details,
        artifacts={"checkpoint": ("torch", checkpoint)},
    )


PRESETS = tuple(
    ComparisonSpec(name, "cell_stream", "exact_cap", prepare, evaluate)
    for name in ("rl_pointer.image_ninecell", "rl_pointer.text_s74")
)


__all__ = ["PRESETS", "policy_query_split"]

"""Test behavior-cloned pointer topology, features, and protocol splits."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

import geodive.comparisons.rl_pointer.evaluate as pointer_evaluate
import geodive.comparisons.rl_pointer.train as pointer_train
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.targets import subtree_member_rows
from geodive.records import empty_rows
from geodive.comparisons.rl_pointer.evaluate import policy_query_split
from geodive.comparisons.rl_pointer.critic import forward_with_value
from geodive.comparisons.rl_pointer.features import FeatureBuilder, SearchEnvironment, TreeSpec, derived_seed
from geodive.comparisons.rl_pointer.model import PointwiseControl, PointerPolicy
from geodive.comparisons.rl_pointer.train import (
    FeatureBank,
    build_demonstrations,
    oracle_subtree_values,
    oracle_trace,
    target_rule_from_prevalence,
)
from geodive.tree import PyramidTree


def _tree() -> TreeSpec:
    children = ((1, 2), (3, 4), (), (), (), (6, 7), (8,), (), ())
    depth = (0, 1, 1, 2, 2, 0, 1, 1, 2)
    return TreeSpec.from_arrays((0, 5), children, depth, depth)


def test_oracle_trace_features_and_partial_sibling_cap() -> None:
    tree = _tree()
    cosine = np.asarray([0.1, 0.2, 0.1, 0.3, 0.9, 0.1, 0.2, 0.1, 0.9], np.float32)
    values = oracle_subtree_values(cosine, tree)
    trace = oracle_trace(tree, cosine, 7, values)
    assert trace.actions.tolist() == [0, 1, 5]
    assert trace.visited.tolist() == [0, 5, 1, 2, 3, 4, 6]
    snapshot = SearchEnvironment(tree, cosine, 7).snapshot()
    raw = FeatureBuilder(tree).raw(snapshot, cosine, cosine + 0.05, np.linspace(0.05, 0.13, 9), budget=7, budget_pct=25)
    assert raw.node.shape == (2, 9)
    assert raw.state.shape == (29,)


def test_policy_split_is_target_grouped_and_seeded() -> None:
    ids = np.arange(8)
    groups = np.asarray([10, 10, 11, 11, 12, 12, 13, 13])
    first = policy_query_split(ids, groups, 0.25, 17)
    second = policy_query_split(ids, groups, 0.25, 17)
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert not np.intersect1d(groups[first[0]], groups[first[1]]).size
    assert derived_seed(2, 1, "policy-query-split") == derived_seed(2, 1, "policy-query-split")


def test_demonstrations_compute_each_oracle_row_once(monkeypatch) -> None:
    tree = _tree()
    cosine = np.arange(18, dtype=np.float32).reshape(2, 9) / 20.0
    bank = FeatureBank(cosine, cosine + 0.1, np.full_like(cosine, 0.2))
    original, calls = pointer_train.oracle_subtree_values, []

    def counted(values, selected_tree):
        calls.append(1)
        return original(values, selected_tree)

    monkeypatch.setattr(pointer_train, "oracle_subtree_values", counted)
    examples = pointer_train.build_demonstrations(tree, bank, seed=3)
    assert isinstance(examples, list)
    assert len(calls) == len(cosine)


def test_oracle_demo_seed_and_sample_fixture() -> None:
    # The fixture pins the oracle-demo RNG stream and sampled progress states.
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/rl_pointer_sampler.json").read_text())
    n_nodes = fixture["trace"]["n_nodes"]
    children = tuple((node + 1,) if node + 1 < n_nodes else () for node in range(n_nodes))
    tree = TreeSpec.from_arrays((0,), children, np.arange(n_nodes), np.arange(n_nodes))
    cosine = np.linspace(0.0, 1.0, n_nodes, dtype=np.float32)
    bank = FeatureBank(
        np.stack([cosine] * 8),
        np.stack([cosine] * 8),
        np.full((8, n_nodes), 0.2, dtype=np.float32),
    )
    examples = build_demonstrations(
        tree,
        bank,
        seed=fixture["sampler_seed"],
        per_bin=fixture["trace"]["per_bin"],
    )
    for expected in fixture["queries"]:
        query = expected["query"]
        assert derived_seed(fixture["sampler_seed"], query, fixture["stream"]) == expected["derived_seed"]
        indices = sorted({example.snapshot.used - 1 for example in examples if example.query_row == query})
        assert indices == expected["sampled_state_indices"]


def test_tie_prevalence_selects_target_rule() -> None:
    assert target_rule_from_prevalence(2e-5) == "canonical_smaller_node_index"
    assert target_rule_from_prevalence(2e-3) == "uniform_over_exact_argmax_set"


def test_feature_bank_cosine_uses_torch_float32_on_run_device(monkeypatch) -> None:
    tree = _tree()
    nodes = np.arange(27, dtype=np.float64).reshape(9, 3) / 27.0
    queries = np.arange(6, dtype=np.float64).reshape(2, 3) / 6.0
    request = SimpleNamespace(
        data=SimpleNamespace(arrays={"node_emb": nodes, "query_emb": queries}),
        device="cpu",
    )
    monkeypatch.setattr(
        pointer_evaluate,
        "rung_matrices",
        lambda module, node, query, indices, device: (
            np.zeros((len(query), len(node)), np.float32),
            np.ones((len(query), len(node)), np.float32),
            None,
        ),
    )
    original, calls = torch.as_tensor, []

    def tracked(value, *args, **kwargs):
        calls.append((np.asarray(value).dtype, kwargs.get("device")))
        return original(value, *args, **kwargs)

    monkeypatch.setattr(pointer_evaluate.torch, "as_tensor", tracked)
    bank = pointer_evaluate._feature_bank(request, object(), tree, np.asarray([0, 1]))
    expected = (original(queries.astype(np.float32)) @ original(nodes.astype(np.float32)).T).numpy()
    np.testing.assert_array_equal(bank.cosine, expected)
    assert calls == [(np.dtype("float32"), "cpu"), (np.dtype("float32"), "cpu")]


def test_final_rank_reuses_device_cosine_bank(monkeypatch) -> None:
    tree = _tree()
    cosine = np.arange(9, dtype=np.float32)[None, :] / 10.0
    bank = FeatureBank(cosine, cosine + 0.1, np.full_like(cosine, 0.2))
    request = SimpleNamespace(
        data=SimpleNamespace(
            arrays={
                "gt": np.asarray([4]),
                "query_emb": np.zeros((1, 2)),
                "node_emb": np.ones((9, 2)),
            }
        ),
        parameters={},
        device="cpu",
    )
    fold = SimpleNamespace(seed=0, index=0, split=SimpleNamespace(node_root=np.zeros(9)))
    monkeypatch.setattr(pointer_evaluate, "_control_priority", lambda *args: np.zeros(9))
    monkeypatch.setattr(pointer_evaluate, "_rollout_pointer", lambda *args: np.asarray([0, 5]))
    monkeypatch.setattr(pointer_evaluate, "_rollout_static", lambda *args: np.asarray([0, 5]))
    observed = []
    monkeypatch.setattr(
        pointer_evaluate,
        "append_visit",
        lambda rows, **kwargs: observed.append(np.asarray(kwargs["retrieval"])),
    )
    pointer_evaluate._append_test_rows(
        empty_rows(),
        [],
        request,
        fold,
        tree,
        bank,
        np.asarray([0]),
        object(),
        object(),
        object(),
        object(),
    )
    assert len(observed) == 6
    for retrieval in observed:
        np.testing.assert_array_equal(retrieval, bank.cosine[0])


def test_outside_target_fails_before_comparison_rows_are_appended() -> None:
    rows, visits = empty_rows(), []
    request = SimpleNamespace(
        data=SimpleNamespace(arrays={"gt": np.asarray([99])}),
        parameters={},
        device="cpu",
    )
    fold = SimpleNamespace(seed=0, index=0, split=SimpleNamespace(node_root=np.zeros(100)))
    with pytest.raises(ValueError, match="global_ids: expected nodes in forest, got outside value"):
        pointer_evaluate._append_test_rows(
            rows,
            visits,
            request,
            fold,
            _tree(),
            None,
            np.asarray([0]),
            None,
            None,
            None,
            None,
        )
    assert not any(rows.values()) and not visits


def test_bc_rejects_empty_evaluation_and_nonpositive_epochs() -> None:
    model = PointerPolicy(dropout=0)
    with pytest.raises(ValueError, match="examples: expected non-empty evaluation states, got 0"):
        pointer_train.evaluate_bc(model, [], None, None, None, None, device="cpu")
    with pytest.raises(ValueError, match="max_epochs: expected positive integer, got 0"):
        pointer_train.train_bc(
            model,
            [],
            [],
            None,
            None,
            None,
            None,
            None,
            device="cpu",
            seed=0,
            max_epochs=0,
            patience=1,
            batch_size=1,
            microbatch_states=1,
            learning_rate=0.001,
            weight_decay=0.0,
            use_tie_targets=False,
        )


def test_models_are_seed_deterministic_and_control_is_pointwise() -> None:
    node = torch.randn(2, 4, 9, generator=torch.Generator().manual_seed(4))
    state, mask = torch.randn(2, 29), torch.ones(2, 4, dtype=torch.bool)
    torch.manual_seed(91)
    first = PointerPolicy(dropout=0).eval()
    torch.manual_seed(91)
    second = PointerPolicy(dropout=0).eval()
    with torch.no_grad():
        torch.testing.assert_close(
            first.forward_logits(node, state, mask), second.forward_logits(node, state, mask), rtol=0, atol=0
        )
        control = PointwiseControl(dropout=0).eval()
        points = torch.randn(5, 7)
        permutation = torch.tensor([3, 0, 4, 1, 2])
        torch.testing.assert_close(control(points[permutation]), control(points)[permutation])


def test_rl_head_seed_override_owns_initialization_and_sampling() -> None:
    tree = PyramidTree(["0_0_0", "1_0_0", "1_0_1"])
    nodes = np.asarray([[1.0, 0.0], [0.8, 0.2], [0.1, 0.9]], np.float32)
    queries = np.asarray([[0.9, 0.1], [0.2, 0.8]], np.float32)
    rows = {"anc_idx": np.asarray([0, 0]), "query_idx": np.asarray([0, 1])}
    options = FitOptions(epochs=1, batch_pairs=2, max_descendants=2, seed_override=173)
    arguments = ("variance_fixedk", nodes, queries, rows, np.ones(3, dtype=np.bool_), subtree_member_rows(tree))
    torch.manual_seed(1)
    first = fit_head(*arguments, base_seed=0, fold=0, tree=tree, options=options)[0]
    torch.manual_seed(999)
    second = fit_head(*arguments, base_seed=0, fold=0, tree=tree, options=options)[0]
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)


def _chain_bank(n_nodes=160):
    children = tuple((node + 1,) if node + 1 < n_nodes else () for node in range(n_nodes))
    tree = TreeSpec.from_arrays((0,), children, np.arange(n_nodes))
    cosine = np.linspace(0, 1, n_nodes, dtype=np.float32)[None]
    return tree, FeatureBank(cosine, cosine + 0.1, np.full_like(cosine, 0.2))


def test_logits_match_critic_route_rng_and_strict_checkpoint_state() -> None:
    torch.manual_seed(91)
    model = PointerPolicy(hidden=16)
    node, state = torch.randn(2, 4, 9), torch.randn(2, 29)
    mask = torch.tensor([[True, True, False, False], [True, True, True, True]])
    calls = []
    handle = model.value_head.register_forward_hook(lambda *args: calls.append(1))
    for training in (False, True):
        model.train(training)
        torch.manual_seed(73)
        expected, value = forward_with_value(model, node, state, mask)
        expected_rng = torch.get_rng_state()
        torch.manual_seed(73)
        actual = model.forward_logits(node, state, mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert value.shape == (2,)
    handle.remove()
    assert calls == [1, 1]
    expected_keys = {"value_head.0.weight", "value_head.0.bias", "value_head.2.weight", "value_head.2.bias"}
    assert {key for key in model.state_dict() if key.startswith("value_head.")} == expected_keys
    restored = PointerPolicy(hidden=16)
    result = restored.load_state_dict(model.state_dict(), strict=True)
    assert not result.missing_keys and not result.unexpected_keys


def test_training_validation_and_rollout_never_evaluate_critic() -> None:
    tree, bank = _chain_bank()
    oracle, examples = pointer_train.build_oracle_demonstrations(tree, bank, seed=3, per_bin=2)
    builder = FeatureBuilder(tree)
    scaler, _ = pointer_train.fit_training_scaler(examples, bank, builder)
    model = PointerPolicy(hidden=16)
    critic_before = {key: value.clone() for key, value in model.value_head.state_dict().items()}

    def fail(*args):
        pytest.fail("critic evaluated on logits-only path")

    handle = model.value_head.register_forward_pre_hook(fail)
    pointer_train.train_bc(
        model,
        examples,
        examples,
        bank,
        bank,
        oracle,
        builder,
        scaler,
        device="cpu",
        seed=3,
        max_epochs=1,
        patience=1,
        batch_size=8,
        microbatch_states=4,
        learning_rate=0.0003,
        weight_decay=0.0001,
        use_tie_targets=False,
    )
    visits = pointer_evaluate._rollout_pointer(model, tree, bank, 0, builder, scaler, 25, "cpu")
    handle.remove()
    assert len(visits) == int(0.25 * tree.n_nodes)
    for key, value in model.value_head.state_dict().items():
        torch.testing.assert_close(value, critic_before[key], rtol=0, atol=0)
    assert all(value.grad is None for value in model.value_head.parameters())


def test_logits_do_not_import_critic(monkeypatch) -> None:
    import builtins

    original = builtins.__import__

    def without_critic(name, *args, **kwargs):
        if name == "geodive.comparisons.rl_pointer.critic":
            raise ModuleNotFoundError(name=name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_critic)
    policy = PointerPolicy(hidden=16).eval()
    node, state = torch.zeros(1, 2, 9), torch.zeros(1, 29)
    mask = torch.ones(1, 2, dtype=torch.bool)
    assert policy.forward_logits(node, state, mask).shape == (1, 2)


@pytest.mark.parametrize(
    "parameters,field",
    [
        ({"budget_pcts": [10, 5, 25]}, "budget_pcts"),
        ({"budget_pcts": [5, 10]}, "budget_pcts"),
        ({"budget_pcts": [5, 10, 30]}, "budget_pcts"),
        ({"max_depth": 5}, "max_depth"),
        ({"max_depth": 4.0}, "max_depth"),
        ({"states_per_bin": 0}, "states_per_bin"),
        ({"states_per_bin": True}, "states_per_bin"),
        ({"states_per_bin": 1.5}, "states_per_bin"),
        ({"oracle_horizon_pct": 24}, "oracle_horizon_pct"),
        ({"oracle_horizon_pct": float("inf")}, "oracle_horizon_pct"),
        ({"tie_prevalence_threshold": -0.1}, "tie_prevalence_threshold"),
        ({"tie_prevalence_threshold": float("nan")}, "tie_prevalence_threshold"),
    ],
)
def test_pointer_recipe_rejects_invalid_values_at_config_load(monkeypatch, tmp_path, parameters, field):
    from geodive.comparisons.config import load_compare_config
    from geodive.config import ConfigError
    from run.compare import main

    def fail(*args):
        pytest.fail("invalid recipe reached cache loading")

    monkeypatch.setattr(pointer_evaluate, "load_descent_data", fail)
    with pytest.raises(ConfigError, match=f"parameters.{field}: expected"):
        pointer_evaluate.prepare(SimpleNamespace(parameters=parameters))
    for name in ("compare_rl.yaml", "text_compare_rl_s74.yaml"):
        raw = yaml.safe_load((Path("run/configs") / name).read_text())
        raw["parameters"].update(parameters)
        config = tmp_path / name
        config.write_text(yaml.safe_dump(raw))
        with pytest.raises(ConfigError, match=f"parameters.{field}: expected"):
            load_compare_config(config)
        with pytest.raises(ConfigError, match=f"parameters.{field}: expected"):
            main(["--config", str(config), "--dry-run"])


def test_explicit_recipe_preserves_feature_tokens_and_default_demonstrations():
    from geodive.comparisons.rl_pointer.recipe import PointerRecipe, recipe_defaults

    defaults = recipe_defaults()
    assert defaults == {
        "budget_pcts": (5, 10, 25),
        "max_depth": 4,
        "states_per_bin": 32,
        "oracle_horizon_pct": 25,
        "tie_prevalence_threshold": 0.001,
    }
    recipe = PointerRecipe.from_parameters({**defaults, "budget_pcts": [5, 10, 25]})
    tree, bank = _chain_bank(500)
    first = pointer_train.build_demonstrations(tree, bank, seed=3)
    second = pointer_train.build_demonstrations(tree, bank, seed=3, recipe=recipe)
    assert len(first) == len(second)
    for implicit, explicit in zip(first, second):
        assert (implicit.action, implicit.budget, implicit.budget_pct, implicit.argmax_actions) == (
            explicit.action,
            explicit.budget,
            explicit.budget_pct,
            explicit.argmax_actions,
        )
        np.testing.assert_array_equal(implicit.snapshot.frontier, explicit.snapshot.frontier)
    snapshot = SearchEnvironment(tree, bank.cosine[0], 125).snapshot()
    for index, pct in enumerate(recipe.budget_pcts):
        args = (snapshot, bank.cosine[0], bank.mu[0], bank.sigma[0])
        implicit = FeatureBuilder(tree).raw(*args, budget=125, budget_pct=pct)
        explicit = FeatureBuilder(tree, recipe=recipe).raw(*args, budget=125, budget_pct=pct)
        np.testing.assert_array_equal(implicit.node, explicit.node)
        np.testing.assert_array_equal(implicit.state, explicit.state)
        np.testing.assert_array_equal(explicit.state[-3:], np.eye(3, dtype=np.float32)[index])
    with pytest.raises(ValueError, match="budget_pct: expected checkpoint token"):
        FeatureBuilder(tree).raw(*args, budget=125, budget_pct=5.9)


def test_recipe_controls_sampling_horizon_and_tie_boundary(monkeypatch):
    from geodive.comparisons.rl_pointer.recipe import PointerRecipe

    recipe = PointerRecipe(states_per_bin=2, oracle_horizon_pct=50, tie_prevalence_threshold=0.25)
    tree, bank = _chain_bank(500)
    original, budgets = pointer_train.oracle_trace, []

    def traced(tree, cosine, budget, values=None):
        budgets.append(budget)
        return original(tree, cosine, budget, values)

    monkeypatch.setattr(pointer_train, "oracle_trace", traced)
    _, examples = pointer_train.build_oracle_demonstrations(tree, bank, seed=3, recipe=recipe)
    prefixes = sorted({example.snapshot.used for example in examples})
    assert budgets == [250]
    assert [sum(low <= used < high for used in prefixes) for low, high in ((1, 25), (25, 50), (50, 125))] == [2, 2, 2]
    assert (
        pointer_train.target_rule_from_prevalence(0.25, threshold=recipe.tie_prevalence_threshold)
        == pointer_train.CANONICAL_TARGET_RULE
    )
    assert (
        pointer_train.target_rule_from_prevalence(0.26, threshold=recipe.tie_prevalence_threshold)
        == pointer_train.UNIFORM_TARGET_RULE
    )
    ties = pointer_train.tie_statistics(examples, threshold=recipe.tie_prevalence_threshold)
    assert ties["threshold"] == 0.25


def test_evaluator_passes_recipe_to_both_demonstration_splits(monkeypatch):
    from geodive.comparisons.rl_pointer.recipe import PointerRecipe

    tree, bank = _chain_bank()
    parameters = {
        "policy_val_frac": 0.5,
        "query_limit": None,
        "states_per_bin": 2,
        "oracle_horizon_pct": 50,
        "tie_prevalence_threshold": 0.25,
    }
    recipe = PointerRecipe.from_parameters(parameters)
    request = SimpleNamespace(parameters=parameters, device="cpu", data=SimpleNamespace(arrays={"gt": np.arange(4)}))
    fold = SimpleNamespace(
        seed=0,
        index=0,
        split=SimpleNamespace(
            train_q=np.arange(3), test_q=np.asarray([3]), train_node_mask=np.ones(tree.n_nodes, dtype=bool)
        ),
    )
    monkeypatch.setattr(pointer_evaluate, "_rung_head", lambda *args: (object(), {}))
    monkeypatch.setattr(pointer_evaluate, "_feature_bank", lambda *args: bank)
    original, sampled = pointer_evaluate.build_oracle_demonstrations, []

    def demonstrations(tree, bank, *, seed, per_bin, recipe):
        sampled.append((per_bin, recipe))
        return original(tree, bank, seed=seed, per_bin=per_bin, recipe=recipe)

    def trained(*args, **kwargs):
        assert args[5].recipe == recipe
        assert kwargs["ties"]["threshold"] == recipe.tie_prevalence_threshold
        return object(), object(), {}

    def appended(*args):
        assert args[-2].recipe == recipe

    monkeypatch.setattr(pointer_evaluate, "build_oracle_demonstrations", demonstrations)
    monkeypatch.setattr(pointer_evaluate, "train_pointer_and_control", trained)
    monkeypatch.setattr(pointer_evaluate, "_append_test_rows", appended)
    monkeypatch.setattr(pointer_evaluate, "_checkpoint_cell", lambda *args: {})
    pointer_evaluate._run_cell(request, fold, tree, None, {}, [], {}, {})
    assert sampled == [(2, recipe), (2, recipe)]

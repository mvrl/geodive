"""Test behavior-cloned pointer topology, features, and protocol splits."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import geodive.comparisons.rl_pointer.evaluate as pointer_evaluate
import geodive.comparisons.rl_pointer.train as pointer_train
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.targets import subtree_member_rows
from geodive.comparisons.common import empty_rows
from geodive.comparisons.rl_pointer.evaluate import derived_seed, policy_query_split
from geodive.comparisons.rl_pointer.features import FeatureBuilder, SearchEnvironment, TreeSpec
from geodive.comparisons.rl_pointer.model import PointwiseControl, PointerPolicy
from geodive.comparisons.rl_pointer.train import FeatureBank, oracle_subtree_values, oracle_trace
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
    raw = FeatureBuilder(tree).raw(snapshot, cosine, cosine + 0.05,
                                   np.linspace(0.05, 0.13, 9), budget=7, budget_pct=25)
    assert raw.node.shape == (2, 9)
    assert raw.state.shape == (29,)


def test_policy_split_is_target_grouped_and_seeded() -> None:
    ids = np.arange(8); groups = np.asarray([10, 10, 11, 11, 12, 12, 13, 13])
    first = policy_query_split(ids, groups, 0.25, 17)
    second = policy_query_split(ids, groups, 0.25, 17)
    np.testing.assert_array_equal(first[0], second[0]); np.testing.assert_array_equal(first[1], second[1])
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


def test_outside_target_fails_before_comparison_rows_are_appended() -> None:
    rows, visits = empty_rows(), []
    request = SimpleNamespace(
        data=SimpleNamespace(arrays={"gt": np.asarray([99])}), parameters={}, device="cpu",
    )
    fold = SimpleNamespace(seed=0, index=0, split=SimpleNamespace(node_root=np.zeros(100)))
    with pytest.raises(ValueError, match="global_ids: expected nodes in forest, got outside value"):
        pointer_evaluate._append_test_rows(
            rows, visits, request, fold, _tree(), None, np.asarray([0]),
            None, None, None, None,
        )
    assert not any(rows.values()) and not visits


def test_bc_rejects_empty_evaluation_and_nonpositive_epochs() -> None:
    model = PointerPolicy(dropout=0)
    with pytest.raises(ValueError, match="examples: expected non-empty evaluation states, got 0"):
        pointer_train.evaluate_bc(model, [], None, None, None, device="cpu")
    with pytest.raises(ValueError, match="max_epochs: expected positive integer, got 0"):
        pointer_train.train_bc(
            model, [], [], None, None, None, None, device="cpu", seed=0,
            max_epochs=0, patience=1, batch_size=1, microbatch_states=1,
            learning_rate=0.001, weight_decay=0.0, use_tie_targets=False,
        )


def test_models_are_seed_deterministic_and_control_is_pointwise() -> None:
    node = torch.randn(2, 4, 9, generator=torch.Generator().manual_seed(4))
    state, mask = torch.randn(2, 29), torch.ones(2, 4, dtype=torch.bool)
    torch.manual_seed(91); first = PointerPolicy(dropout=0).eval()
    torch.manual_seed(91); second = PointerPolicy(dropout=0).eval()
    with torch.no_grad():
        torch.testing.assert_close(first(node, state, mask)[0], second(node, state, mask)[0], rtol=0, atol=0)
        control = PointwiseControl(dropout=0).eval(); points = torch.randn(5, 7); permutation = torch.tensor([3, 0, 4, 1, 2])
        torch.testing.assert_close(control(points[permutation]), control(points)[permutation])


def test_rl_head_seed_override_owns_initialization_and_sampling() -> None:
    tree = PyramidTree(["0_0_0", "1_0_0", "1_0_1"])
    nodes = np.asarray([[1.0, 0.0], [0.8, 0.2], [0.1, 0.9]], np.float32)
    queries = np.asarray([[0.9, 0.1], [0.2, 0.8]], np.float32)
    rows = {"anc_idx": np.asarray([0, 0]), "query_idx": np.asarray([0, 1])}
    options = FitOptions(epochs=1, batch_pairs=2, max_descendants=2, seed_override=173)
    arguments = ("variance_fixedk", nodes, queries, rows, np.ones(3, dtype=np.bool_),
                 subtree_member_rows(tree))
    torch.manual_seed(1)
    first = fit_head(*arguments, base_seed=0, fold=0, tree=tree, options=options)[0]
    torch.manual_seed(999)
    second = fit_head(*arguments, base_seed=0, fold=0, tree=tree, options=options)[0]
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)

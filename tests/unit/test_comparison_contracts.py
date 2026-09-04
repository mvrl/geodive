"""Test cross-arm comparison input and configuration contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from geodive.comparisons.config import load_compare_config, validate_compare_config
from geodive.comparisons import adapter_overlap, mechanisms, otm, sampled_targets, tdm
from geodive.comparisons.common import canonical_records, comparison_output, empty_rows
from geodive.comparisons.rl_pointer import evaluate as pointer
from geodive.bounds.targets import subtree_member_rows
from geodive.protocol import node_root_index, site_kfold
from geodive.records import CanonicalRecord


ROOT = Path(__file__).parents[2]


def _record(query: int, site: int) -> CanonicalRecord:
    return CanonicalRecord(
        query_id=query, site_id=site, seed=0, fold=0, method="sizeaware",
        requested_cap=None, realized_cap=None, visits=(),
        metrics={"budget_pct": 5.0, "reached": True, "rank": 1},
    )


def _overlap(left, right):
    return adapter_overlap.OverlapRequest(
        tuple(left), tuple(right),
        {"arms": ["sizeaware"], "budget_pcts": [5.0], "k_values": [1], "n_boot": 4},
        {"count": 2},
    )


def test_overlap_requires_equal_keys_and_sites() -> None:
    with pytest.raises(ValueError, match="equal configured cohorts"):
        adapter_overlap.evaluate(_overlap([_record(1, 4), _record(2, 5)], [_record(1, 4)]))
    with pytest.raises(ValueError, match="records.site"):
        adapter_overlap.evaluate(_overlap([_record(1, 4)], [_record(1, 9)]))


def test_overlap_requires_every_configured_arm_budget_cell() -> None:
    request = replace(_overlap([_record(1, 4)], [_record(1, 4)]),
                      parameters={"arms": ["sizeaware"], "budget_pcts": [5.0, 10.0],
                                  "k_values": [1], "n_boot": 4})
    with pytest.raises(ValueError, match="expected matched rows.*budget_pct 10, got 0"):
        adapter_overlap.evaluate(request)


def test_comparison_summary_requires_rows_for_every_arm() -> None:
    with pytest.raises(ValueError, match="records: expected at least one comparison row, got 0"):
        comparison_output(canonical_records(("a",), empty_rows()), preset="test", dataset="test", k_values=[1])
    row = {"seed": 0, "fold": 0, "query": 0, "site": 0, "arm": 0,
           "budget_pct": 5.0, "requested_cap": 1, "realized_cap": 1,
           "reached": 1, "rank": 1}
    records = canonical_records(("a", "b"), {key: [value] for key, value in row.items()})
    with pytest.raises(ValueError, match="records.arm: expected rows for 'b', got 0"):
        comparison_output(records, preset="test", dataset="test", k_values=[1])


def test_sampled_target_records_use_each_ancestor_root(
    monkeypatch, comparison_data,
) -> None:
    count = len(comparison_data.arrays["anc_idx"])
    monkeypatch.setattr(
        sampled_targets, "_one_seed",
        lambda request, seed: (np.zeros(count, np.float32), np.full(count, 4, np.int64)),
    )
    monkeypatch.setattr(
        sampled_targets, "_cv_sensitivity", lambda request: {"per_cell": {}, "pooled": {}},
    )
    request = sampled_targets.SampledTargetRequest(
        comparison_data,
        {"sensitivity_seeds": [0], "sampling_seed": 0, "max_descendants": 2},
    )
    records = sampled_targets.evaluate(request).records
    expected = node_root_index(comparison_data.tree)[comparison_data.arrays["anc_idx"]]
    np.testing.assert_array_equal(records.columns["site"], expected)
    assert len(np.unique(records.columns["site"])) > 1


@pytest.mark.parametrize(
    "module,prepare,head_field,preset",
    [
        (mechanisms, mechanisms.prepare, "head_bundle", "mechanisms.paper"),
        (otm, otm.prepare, "baseline_head_bundle", "otm.image_fullgrid"),
        (pointer, pointer.prepare, "head_bundle", "rl_pointer.image_ninecell"),
        (tdm, tdm.prepare, "head_bundle", "tdm.paper"),
    ],
)
def test_comparison_bundles_require_cache_identity(
    monkeypatch, comparison_data, module, prepare, head_field, preset,
) -> None:
    monkeypatch.setattr(module, "load_descent_data", lambda path: comparison_data)
    monkeypatch.setattr(
        module, "read_head_bundle",
        lambda *args, **kwargs: SimpleNamespace(cache_identity={"identity": "other"}),
    )
    config = SimpleNamespace(
        parameters={"cache": "cache", head_field: "heads"},
        device="cpu", preset=preset, timed=False,
    )
    with pytest.raises(ValueError, match="cache_identity"):
        prepare(config)


def test_comparison_bundles_require_outer_fold_splits(comparison_data) -> None:
    fold = site_kfold(
        comparison_data.tree, comparison_data.arrays["gt"], k=2, seed=0,
    )[0]
    record = SimpleNamespace(
        train_q=np.asarray(fold.split.train_q[:-1]),
        val_q=np.asarray(fold.split.val_q), test_q=np.asarray(fold.split.test_q),
    )
    bundle = SimpleNamespace(
        head_specs={"sizeaware": {}, "variance_fixedk": {}},
        select=lambda *args: record,
    )
    members = subtree_member_rows(comparison_data.tree)
    with pytest.raises(ValueError, match="head.train_q"):
        mechanisms._head(
            "sizeaware",
            mechanisms.MechanismRequest(comparison_data, bundle, {}, "cpu", "mechanisms.paper"),
            fold, members,
        )
    with pytest.raises(ValueError, match="head.train_q"):
        otm._warm_module(
            otm.OTMRequest(
                comparison_data, bundle, {}, "cpu", "otm.image_fullgrid", False,
            ),
            fold, "sizeaware", members,
        )
    with pytest.raises(ValueError, match="head.train_q"):
        pointer._rung_head(
            pointer.PointerRequest(
                comparison_data, bundle, {}, "cpu", "rl_pointer.image_ninecell",
            ),
            fold, fold.split.train_q, members,
        )


def test_comparison_bundles_require_requested_heads(comparison_data) -> None:
    bundle = SimpleNamespace(head_specs={})
    fold = SimpleNamespace(seed=0, index=0)
    with pytest.raises(ValueError, match="head_bundle.head_specs: expected 'sizeaware', got"):
        mechanisms._head(
            "sizeaware", mechanisms.MechanismRequest(
                comparison_data, bundle, {}, "cpu", "mechanisms.paper",
            ), fold, (),
        )
    with pytest.raises(ValueError, match="head_bundle.head_specs: expected 'variance_fixedk', got"):
        pointer._rung_head(
            pointer.PointerRequest(
                comparison_data, bundle, {}, "cpu", "rl_pointer.image_ninecell",
            ), fold, np.asarray([0]), (),
        )


def test_fixed_and_fail_closed_comparison_configuration() -> None:
    vas = load_compare_config(ROOT / "eval/configs/compare_vas.yaml")
    with pytest.raises(ValueError, match="parameters.reward"):
        validate_compare_config(replace(vas, parameters={**vas.parameters, "reward": "targte"}))
    for field in ("epochs", "baseline_epochs"):
        with pytest.raises(ValueError, match=rf"parameters\.{field}: expected positive integer"):
            validate_compare_config(replace(vas, parameters={**vas.parameters, field: 0}))
    pointer_config = load_compare_config(ROOT / "eval/configs/compare_rl.yaml")
    assert "budget_pcts" not in pointer_config.parameters
    with pytest.raises(ValueError, match="parameters.cells"):
        validate_compare_config(
            replace(pointer_config, parameters={**pointer_config.parameters, "cells": ["s0fx"]})
        )
    for field in ("bc_epochs", "head_epochs"):
        with pytest.raises(ValueError, match=rf"parameters\.{field}: expected positive integer"):
            validate_compare_config(replace(pointer_config, parameters={**pointer_config.parameters, field: False}))
    mechanisms_config = load_compare_config(ROOT / "eval/configs/compare_mechanisms.yaml")
    with pytest.raises(ValueError, match="parameters.query_limit"):
        validate_compare_config(
            replace(mechanisms_config, parameters={**mechanisms_config.parameters, "query_limit": -1})
        )


def test_shipped_comparison_outputs_and_sidecars_are_disjoint() -> None:
    configs = [
        load_compare_config(path)
        for path in sorted((ROOT / "eval/configs").glob("compare_*.yaml"))
    ]
    assert len(configs) == 15
    outputs = [Path(config.output) for config in configs]
    records = [path.with_name(path.name.removesuffix(".json") + ".records.npz") for path in outputs]
    assert len(outputs) == len(set(outputs))
    assert len(records) == len(set(records))
    systems_config = next(config for config in configs if config.preset == "systems.paper")
    assert Path(systems_config.parameters["records"]) != records[configs.index(systems_config)]

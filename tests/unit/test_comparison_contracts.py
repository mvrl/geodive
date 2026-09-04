"""Test cross-arm comparison input and configuration contracts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from geodive.comparisons.config import load_compare_config, validate_compare_config
from geodive.comparisons import mechanisms, otm, sampled_targets, tdm
from geodive.comparisons.studies import adapter_overlap
from geodive.comparisons.spec import comparison_output
from geodive.comparisons.rl_pointer import evaluate as pointer
from geodive.bounds.targets import subtree_member_rows
from geodive.protocol import node_root_index, site_kfold
from geodive.records import (
    CanonicalRecord,
    CapValue,
    make_canonical_records,
    empty_rows,
    read_external_npz,
    write_canonical_records,
)


ROOT = Path(__file__).parents[2]


def _record(query: int, site: int) -> CanonicalRecord:
    return CanonicalRecord(
        query_id=query,
        site_id=site,
        seed=0,
        fold=0,
        method="sizeaware",
        requested_cap=None,
        realized_cap=None,
        visits=(),
        metrics={"budget_pct": 5.0, "reached": True, "rank": 1},
    )


def _overlap(left, right):
    return adapter_overlap.OverlapRequest(
        tuple(left),
        tuple(right),
        {"arms": ["sizeaware"], "budget_pcts": [5.0], "k_values": [1], "n_boot": 4},
        {"count": 2},
    )


def test_overlap_requires_equal_keys_and_sites() -> None:
    with pytest.raises(ValueError, match="equal configured cohorts"):
        adapter_overlap.evaluate(_overlap([_record(1, 4), _record(2, 5)], [_record(1, 4)]))
    with pytest.raises(ValueError, match="records.site"):
        adapter_overlap.evaluate(_overlap([_record(1, 4)], [_record(1, 9)]))


def test_overlap_requires_every_configured_arm_budget_cell() -> None:
    request = replace(
        _overlap([_record(1, 4)], [_record(1, 4)]),
        parameters={"arms": ["sizeaware"], "budget_pcts": [5.0, 10.0], "k_values": [1], "n_boot": 4},
    )
    with pytest.raises(ValueError, match="expected matched rows.*budget_pct 10, got 0"):
        adapter_overlap.evaluate(request)


def test_overlap_distributional_percentages_match_canonical_records(tmp_path) -> None:
    distributional = tmp_path / "distributional.npz"
    np.savez(
        distributional,
        arms=np.asarray(["sizeaware"]),
        arm=np.asarray([0, 0]),
        query=np.asarray([1, 1]),
        site=np.asarray([4, 4]),
        seed=np.asarray([0, 0]),
        fold=np.asarray([0, 0]),
        pct=np.asarray([5.0, 10.0]),
        reached=np.asarray([True, True]),
        rank=np.asarray([2, 1]),
    )
    original_bytes = distributional.read_bytes()
    decoded = read_external_npz(distributional)
    assert [view.aliases["pct"] for view in decoded] == [5.0, 10.0]
    assert all("budget_pct" not in view.record.metrics for view in decoded)
    canonical = tmp_path / "canonical.npz"
    rows = {
        "seed": [0, 0],
        "fold": [0, 0],
        "query": [1, 1],
        "site": [4, 4],
        "arm": [0, 0],
        "budget_pct": [5.0, 10.0],
        "requested_cap": [1, 2],
        "realized_cap": [1, 2],
        "reached": [1, 1],
        "rank": [2, 1],
    }
    write_canonical_records(canonical, make_canonical_records(("sizeaware",), rows))
    distributional_records = adapter_overlap._records(str(distributional))
    canonical_rows = adapter_overlap._records(str(canonical))
    request = replace(
        _overlap(canonical_rows, distributional_records),
        parameters={"arms": ["sizeaware"], "budget_pcts": [5.0, 10.0], "k_values": [1], "n_boot": 4},
    )
    actual = adapter_overlap.evaluate(request)
    expected = adapter_overlap.evaluate(replace(request, heldout=canonical_rows))
    assert actual.summary == expected.summary
    for key, values in expected.records.payload().items():
        np.testing.assert_array_equal(actual.records.payload()[key], values)
    assert distributional.read_bytes() == original_bytes
    assert distributional_records == tuple(view.record for view in decoded)


def test_overlap_uses_requested_percentage_and_rejects_missing_budget() -> None:
    record = replace(
        _record(1, 4),
        metrics={"reached": True, "rank": 1},
        requested_cap=CapValue(count=2, percent=5.0),
        realized_cap=CapValue(count=1, percent=2.5),
    )
    assert set(adapter_overlap._index([record])) == {(0, 1, "sizeaware", 5.0)}
    with pytest.raises(ValueError, match="records.budget_pct: expected requested percentage"):
        adapter_overlap._index([replace(record, requested_cap=None)])


def test_comparison_summary_requires_rows_for_every_arm() -> None:
    with pytest.raises(ValueError, match="records: expected at least one comparison row, got 0"):
        comparison_output(make_canonical_records(("a",), empty_rows()), preset="test", dataset="test", k_values=[1])
    row = {
        "seed": 0,
        "fold": 0,
        "query": 0,
        "site": 0,
        "arm": 0,
        "budget_pct": 5.0,
        "requested_cap": 1,
        "realized_cap": 1,
        "reached": 1,
        "rank": 1,
    }
    records = make_canonical_records(("a", "b"), {key: [value] for key, value in row.items()})
    with pytest.raises(ValueError, match="records.arm: expected rows for 'b', got 0"):
        comparison_output(records, preset="test", dataset="test", k_values=[1])


def test_sampled_target_records_use_each_ancestor_root(
    monkeypatch,
    comparison_data,
) -> None:
    count = len(comparison_data.arrays["anc_idx"])
    monkeypatch.setattr(
        sampled_targets,
        "_one_seed",
        lambda request, seed: (np.zeros(count, np.float32), np.full(count, 4, np.int64)),
    )
    monkeypatch.setattr(
        sampled_targets,
        "_cv_sensitivity",
        lambda request: {"per_cell": {}, "pooled": {}},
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
    monkeypatch,
    comparison_data,
    module,
    prepare,
    head_field,
    preset,
) -> None:
    monkeypatch.setattr(module, "load_descent_data", lambda path: comparison_data)
    monkeypatch.setattr(
        module,
        "read_head_bundle",
        lambda *args, **kwargs: SimpleNamespace(cache_identity={"identity": "other"}),
    )
    config = SimpleNamespace(
        parameters={"cache": "cache", head_field: "heads"},
        device="cpu",
        preset=preset,
        timed=False,
    )
    with pytest.raises(ValueError, match="cache_identity"):
        prepare(config)


def test_comparison_bundles_require_outer_fold_splits(comparison_data) -> None:
    fold = site_kfold(
        comparison_data.tree,
        comparison_data.arrays["gt"],
        k=2,
        seed=0,
    )[0]
    record = SimpleNamespace(
        train_q=np.asarray(fold.split.train_q[:-1]),
        val_q=np.asarray(fold.split.val_q),
        test_q=np.asarray(fold.split.test_q),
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
            fold,
            members,
        )
    with pytest.raises(ValueError, match="head.train_q"):
        otm._warm_module(
            otm.OTMRequest(
                comparison_data,
                bundle,
                {},
                "cpu",
                "otm.image_fullgrid",
                False,
            ),
            fold,
            "sizeaware",
            members,
        )
    with pytest.raises(ValueError, match="head.train_q"):
        pointer._rung_head(
            pointer.PointerRequest(
                comparison_data,
                bundle,
                {},
                "cpu",
                "rl_pointer.image_ninecell",
            ),
            fold,
            fold.split.train_q,
            members,
        )


def test_comparison_bundles_require_requested_heads(comparison_data) -> None:
    bundle = SimpleNamespace(head_specs={})
    fold = SimpleNamespace(seed=0, index=0)
    with pytest.raises(ValueError, match="head_bundle.head_specs: expected 'sizeaware', got"):
        mechanisms._head(
            "sizeaware",
            mechanisms.MechanismRequest(
                comparison_data,
                bundle,
                {},
                "cpu",
                "mechanisms.paper",
            ),
            fold,
            (),
        )
    with pytest.raises(ValueError, match="head_bundle.head_specs: expected 'variance_fixedk', got"):
        pointer._rung_head(
            pointer.PointerRequest(
                comparison_data,
                bundle,
                {},
                "cpu",
                "rl_pointer.image_ninecell",
            ),
            fold,
            np.asarray([0]),
            (),
        )


def test_fixed_and_fail_closed_comparison_configuration() -> None:
    vas = load_compare_config(ROOT / "run/configs/compare_vas.yaml")
    with pytest.raises(ValueError, match="parameters.reward"):
        validate_compare_config(replace(vas, parameters={**vas.parameters, "reward": "targte"}))
    for field in ("epochs", "baseline_epochs"):
        with pytest.raises(ValueError, match=rf"parameters\.{field}: expected positive integer"):
            validate_compare_config(replace(vas, parameters={**vas.parameters, field: 0}))
    pointer_config = load_compare_config(ROOT / "run/configs/compare_rl.yaml")
    assert pointer_config.parameters["budget_pcts"] == [5, 10, 25]
    with pytest.raises(ValueError, match="parameters.cells"):
        validate_compare_config(replace(pointer_config, parameters={**pointer_config.parameters, "cells": ["s0fx"]}))
    for field in ("bc_epochs", "head_epochs"):
        with pytest.raises(ValueError, match=rf"parameters\.{field}: expected positive integer"):
            validate_compare_config(replace(pointer_config, parameters={**pointer_config.parameters, field: False}))
    mechanisms_config = load_compare_config(ROOT / "run/configs/compare_mechanisms.yaml")
    with pytest.raises(ValueError, match="parameters.query_limit"):
        validate_compare_config(
            replace(mechanisms_config, parameters={**mechanisms_config.parameters, "query_limit": -1})
        )


def test_shipped_comparison_outputs_and_sidecars_are_disjoint() -> None:
    configs = [load_compare_config(path) for path in sorted((ROOT / "run/configs").glob("compare_*.yaml"))]
    assert len(configs) == 16
    outputs = [Path(config.output) for config in configs]
    records = [path.with_name(path.name.removesuffix(".json") + ".records.npz") for path in outputs]
    assert len(outputs) == len(set(outputs))
    assert len(records) == len(set(records))
    manifest_config = next(config for config in configs if config.preset == "zoomeye.manifest")
    output = Path(manifest_config.output)
    manifest = output.with_name(output.name.removesuffix(".json") + ".manifest.jsonl")
    assert manifest not in outputs + records
    for config in configs:
        if "manifest" in config.parameters:
            assert Path(config.parameters["manifest"]) == manifest
    systems_config = next(config for config in configs if config.preset == "systems.paper")
    assert Path(systems_config.parameters["records"]) != records[configs.index(systems_config)]

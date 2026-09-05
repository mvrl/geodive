"""Verify publication lineage against configs and the frozen manifest."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from geodive.cache.config import CacheConfig
from geodive.descent.config import DescentConfig
from geodive.io import artifact_sibling
from geodive.publication.config import load_report_config
from geodive.publication.inputs import load_records
from geodive.publication.lineage import (
    ASSET_INPUTS,
    BUNDLE_SOURCES,
    UNCONSUMED_INPUTS,
    lineage_rows,
)
from geodive.records import make_canonical_records
from tools.freeze_resolved_configs import resolved_config_loader

ROOT = Path(__file__).parents[2]
MANIFEST = json.loads((ROOT / "paper/submitted/manifest.json").read_text())

# Each pair names the consumed bundle file and the emitted recipe file.
BUNDLE_FILENAMES = {
    "bound_cache": ("cropmid_final_dense20k.npz", "image.npz"),
    "main_controls": ("cascade_cv.json", "cascade.paper.json"),
    "policy_otm": ("otm_fullgrid.records.npz", "otm.image_fullgrid.records.npz"),
    "policy_vas": ("vas_fullgrid.records.npz", "vas.paper_fullgrid.records.npz"),
    "tdm_records": ("run_ambient111.records.npz", "tdm_paper.records.npz"),
}
RECORD_INPUTS = (
    "adaptive_records",
    "budget_records",
    "mechanism_records",
    "policy_otm",
    "policy_vas",
    "router_records",
    "router_visited",
    "tdm_records",
)


def _producer_config(key: str):
    path = ROOT / BUNDLE_SOURCES[key]
    return resolved_config_loader(path)(path)


def test_bundle_sources_match_both_profiles_and_manifest() -> None:
    expected = set(BUNDLE_SOURCES)
    for filename in ("tables.yaml", "tables_camera_ready.yaml"):
        config = load_report_config(ROOT / "paper/configs" / filename)
        assert expected == set(config.bundle_inputs)
    assert expected == {row["name"] for row in MANIFEST["external_inputs"]}
    assert len(expected) == 54


def test_asset_inputs_match_manifest_and_partition_bundle_sources() -> None:
    assert set(ASSET_INPUTS) == set(MANIFEST["assets"])
    assert len(ASSET_INPUTS) == 33
    consumed = set().union(*(set(inputs) for inputs in ASSET_INPUTS.values()))
    assert consumed.union(UNCONSUMED_INPUTS) == set(BUNDLE_SOURCES)
    assert consumed.isdisjoint(UNCONSUMED_INPUTS)


def test_local_producer_recipes_exist() -> None:
    bundle = load_report_config(ROOT / "paper/configs/tables.yaml").bundle_inputs
    assert {key for key, producer in BUNDLE_SOURCES.items() if producer} == {
        *RECORD_INPUTS,
        "bound_cache",
        "main_controls",
    }
    for key, producer in BUNDLE_SOURCES.items():
        if producer:
            assert (ROOT / producer).is_file()
            config = _producer_config(key)
            suffix = ".npz" if isinstance(config, CacheConfig) else ".records.npz"
            if key == "main_controls":
                emitted = Path(config.output).name
                consumed = (Path(bundle[key]) / "cascade_cv.json").name
            else:
                emitted = artifact_sibling(config.output, suffix).name
                consumed = Path(bundle[key]).name
            assert (consumed, emitted) == BUNDLE_FILENAMES.get(key, (consumed, consumed)), key


@pytest.mark.parametrize("key", RECORD_INPUTS)
def test_producer_runner_records_support_paper_reader(key, monkeypatch, comparison_data) -> None:
    from geodive.comparisons import runner as compare_runner
    from geodive.descent import runner as descent_runner

    config = _producer_config(key)
    if isinstance(config, DescentConfig):
        arms = config.policies
    else:
        arms = {"policy_otm": ("otm_r0",), "policy_vas": ("vas_flat_leaf",)}[key]
    count = len(arms)
    records = make_canonical_records(
        arms,
        {
            "seed": np.zeros(count, dtype=int),
            "fold": np.zeros(count, dtype=int),
            "query": np.arange(count),
            "site": np.zeros(count, dtype=int),
            "arm": np.arange(count),
            "budget_pct": np.full(count, 5.0),
            "requested_cap": np.ones(count, dtype=int),
            "realized_cap": np.ones(count, dtype=int),
            "reached": np.ones(count, dtype=int),
            "rank": np.ones(count, dtype=int),
        },
    )
    result = SimpleNamespace(
        records=records, heads=(), table={}, paired={}, selection=(), fit={}, tau_grid=(), summary={}, artifacts={}
    )
    if isinstance(config, DescentConfig):
        monkeypatch.setattr(descent_runner, "load_descent_data", lambda path: comparison_data)
        monkeypatch.setattr(descent_runner, "read_head_bundle", lambda *args, **kwargs: None)
        monkeypatch.setattr(descent_runner, "run_descent", lambda *args, **kwargs: result)
        descent_runner.execute(config, "error")
    else:
        spec = replace(
            compare_runner.get_comparison_spec(config.preset),
            prepare=lambda value: value,
            evaluate=lambda value: result,
        )
        monkeypatch.setattr(compare_runner, "get_comparison_spec", lambda preset: spec)
        compare_runner.execute(config, "error")
    path = artifact_sibling(config.output, ".records.npz")
    loaded = load_records(path)
    assert loaded["arms"] == arms
    for column in ("seed", "fold", "query", "site", "arm", "rank", "reached"):
        np.testing.assert_array_equal(loaded[column], records.columns[column])
    np.testing.assert_array_equal(loaded["budget"], records.columns["budget_pct"])
    assert set(path.parent.iterdir()) == {Path(config.output), path}


def test_cache_producer_writes_bundle_array_sibling(monkeypatch, comparison_data) -> None:
    from geodive.cache import runner, store

    config = _producer_config("bound_cache")
    monkeypatch.setattr(runner, "_encoder", lambda value: None)
    monkeypatch.setattr(runner, "_evalset", lambda value: None)
    monkeypatch.setattr(store, "validate_bound_cache", lambda path: None)

    def build_cache(evalset, encoder, output, **kwargs):
        return store.write_bound_cache(output, comparison_data.arrays, comparison_data.metadata, mode=kwargs["mode"])

    monkeypatch.setattr(runner, "build_image_cache", build_cache)
    runner.execute(config, "error")
    path = artifact_sibling(config.output, ".npz")
    with np.load(path, allow_pickle=False) as arrays:
        for key in ("size_fracs", "gt"):
            np.testing.assert_array_equal(arrays[key], comparison_data.arrays[key])
    assert artifact_sibling(config.output, ".json").is_file()


def test_main_controls_producer_writes_cascade_reader_fields(monkeypatch, comparison_data) -> None:
    from geodive.comparisons import runner
    from geodive.comparisons.cascade import CascadeRequest

    config = _producer_config("main_controls")
    request = CascadeRequest(
        comparison_data,
        comparison_data.arrays["node_emb"],
        comparison_data.arrays["query_emb"],
        config.parameters,
        config.device,
    )
    spec = replace(runner.get_comparison_spec(config.preset), prepare=lambda value: request)
    monkeypatch.setattr(runner, "get_comparison_spec", lambda preset: spec)
    runner.execute(config, "error")
    summary = json.loads(Path(config.output).read_text())
    rows = summary["arms"]["lores96"]["rows"]
    assert [row["K"] for row in rows] == list(config.parameters["shortlists"])
    for row in rows:
        assert {"R@1", "R@5", "R@10", "MRR"} <= row.keys()


def test_lineage_rows_use_table_inputs_and_external_labels() -> None:
    rows = lineage_rows()
    assert rows[0] == {
        "asset": "M-F1",
        "normalized_input": "",
        "bundle_inputs": "",
        "producer": "external bundle",
    }
    m_t1 = [row for row in rows if row["asset"] == "M-T1"]
    assert {row["normalized_input"] for row in m_t1} == {"m_t1_ablation"}
    assert [row["bundle_inputs"] for row in m_t1] == ["router_records", "ablation_text"]
    assert [row["producer"] for row in m_t1] == ["run/configs/descent_router.yaml", "external bundle"]
    u5 = [row for row in rows if row["asset"] == "U-5"]
    assert [row["producer"] for row in u5] == [
        "run/configs/descent_router.yaml",
        "run/configs/descent_budget_sweep.yaml",
        "run/configs/descent_adaptive.yaml",
    ]

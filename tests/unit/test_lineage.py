"""Verify publication lineage against configs and the frozen manifest."""

from __future__ import annotations

import json
from pathlib import Path

from geodive.publication.assets import PROSE_FIELDS
from geodive.publication.config import load_report_config
from geodive.publication.lineage import (
    ASSET_INPUTS,
    BUNDLE_SOURCES,
    UNCONSUMED_INPUTS,
    lineage_rows,
)

ROOT = Path(__file__).parents[2]
MANIFEST = json.loads((ROOT / "paper/submitted/manifest.json").read_text())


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


def test_prose_inputs_follow_the_declared_fields() -> None:
    for index in range(1, 7):
        asset = f"S-P{index}"
        assert ASSET_INPUTS[asset] == tuple(PROSE_FIELDS[asset])


def test_local_producer_recipes_exist() -> None:
    for source in BUNDLE_SOURCES.values():
        if source.producer:
            assert (ROOT / source.producer).is_file()


def test_lineage_rows_use_table_inputs_and_external_labels() -> None:
    rows = lineage_rows()
    assert rows[0] == {
        "asset": "M-F1", "normalized_input": "",
        "bundle_inputs": "", "producer": "external bundle",
    }
    m_t1 = [row for row in rows if row["asset"] == "M-T1"]
    assert {row["normalized_input"] for row in m_t1} == {"m_t1_ablation"}
    assert [row["bundle_inputs"] for row in m_t1] == ["router_records", "ablation_text"]

"""Verify single-recipe producer attribution for publication assets."""

from pathlib import Path

from geodive.descent.config import load_descent_config
from geodive.publication.lineage import ASSET_INPUTS, BUNDLE_SOURCES
from geodive.publication.publish import _producer

ROOT = Path(__file__).parents[2]


def test_asset_producers_keep_manifest_schema() -> None:
    for asset in ASSET_INPUTS:
        producer = _producer(asset)
        assert set(producer) == {"script", "config"}
        for path in producer.values():
            assert isinstance(path, str)
            assert (ROOT / path).is_file()


def test_universal_record_producers_follow_bundle_lineage() -> None:
    for asset, key in (("U-4", "mechanism_records"), ("U-5", "router_records")):
        assert _producer(asset) == {"script": "run/descent.py", "config": BUNDLE_SOURCES[key]}
    assert {BUNDLE_SOURCES[key] for key in ASSET_INPUTS["U-5"]} == {
        "run/configs/descent_router.yaml",
        "run/configs/descent_budget_sweep.yaml",
        "run/configs/descent_adaptive.yaml",
    }


def test_universal_text_producer_names_gallery_summary() -> None:
    producer = _producer("U-3")
    assert producer == {"script": "run/descent.py", "config": "run/configs/text_descent_gallery_s74.yaml"}
    config = load_descent_config(ROOT / producer["config"])
    assert Path(config.output).name == "gallery_s74_ext.json"

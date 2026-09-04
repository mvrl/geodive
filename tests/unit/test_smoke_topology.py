"""Test depth-one and depth-two synthetic smoke-forest topology."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from geodive.cache.config import CacheConfig, load_cache_config
from geodive.config import ConfigError
from geodive.data.synthetic import build_smoke_evalset
from geodive.tree import PyramidTree

ROOT = Path(__file__).parents[2]
CONFIGS = ROOT / "run/configs"
SMOKE_OPTIONS = {
    "num_queries": 24,
    "seed": 0,
    "min_pixel_area": 0,
    "gallery_size": None,
    "tile_px": 32,
}


def _write_variant(tmp_path: Path, source: Path, update) -> Path:
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    update(raw)
    path = tmp_path / source.name
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_depth_one_smoke_topology_has_one_expansion() -> None:
    evalset = build_smoke_evalset(**SMOKE_OPTIONS)
    expected = []
    for site in range(6):
        x = 100 + site
        expected.append(f"10_{x}_{x}")
        expected.extend(
            f"11_{2 * x + dx}_{2 * x + dy}"
            for dx in range(2)
            for dy in range(2)
        )
    assert evalset.gallery_ids == sorted(expected)
    assert len(evalset.gallery_ids) == 30
    assert {tile.split("_", 1)[0] for tile in evalset.gallery_ids} == {"10", "11"}
    assert len(evalset.queries) == 24
    assert all(query.target_id.startswith("11_") for query in evalset.queries)


def test_depth_two_smoke_topology_has_two_expansions() -> None:
    evalset = build_smoke_evalset(**SMOKE_OPTIONS, depth=2)
    tree = PyramidTree(evalset.gallery_ids)
    assert len(evalset.gallery_ids) == 126
    assert {tile.split("_", 1)[0] for tile in evalset.gallery_ids} == {"10", "11", "12"}
    assert tree.index_view().depth.max() == 2
    assert all(query.target_id.startswith("12_") for query in evalset.queries)


def test_smoke_topology_rejects_non_positive_depth() -> None:
    with pytest.raises(ValueError, match="depth: expected positive integer, got 0"):
        build_smoke_evalset(**SMOKE_OPTIONS, depth=0)


def test_dataset_options_default_and_depth_value(tmp_path: Path) -> None:
    shallow = load_cache_config(CONFIGS / "cache_smoke.yaml")
    deep = load_cache_config(CONFIGS / "cache_smoke_deep.yaml")
    assert isinstance(shallow, CacheConfig)
    assert isinstance(deep, CacheConfig)
    assert shallow.dataset_options == {}
    assert deep.dataset_options == {"depth": 2}
    path = _write_variant(
        tmp_path,
        CONFIGS / "cache_smoke.yaml",
        lambda raw: raw.update({"dataset": "my_tiles", "dataset_options": {"depth": 2}}),
    )
    with pytest.raises(ConfigError, match="dataset_options: expected empty mapping for a dataset directory"):
        load_cache_config(path)


@pytest.mark.parametrize("options", [{"depth": 0}, {"depth": -1}, {"depth": True}, {"depth": "2"}, {"width": 2}])
def test_dataset_options_are_validated_before_building(tmp_path: Path, options) -> None:
    path = _write_variant(
        tmp_path, CONFIGS / "cache_smoke.yaml",
        lambda raw: raw.update(dataset_options=options),
    )
    with pytest.raises(ConfigError, match="dataset_options"):
        load_cache_config(path)

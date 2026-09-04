"""Test deterministic ZoomEye cohort selection and manifest preparation on synthetic imagery."""

import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from geodive.cache.image import build_image_cache
from geodive.comparisons.config import load_compare_config, validate_compare_config
from geodive.comparisons.runner import execute
from geodive.comparisons.zoomeye import build_manifest, selection
from geodive.comparisons.zoomeye.images import ImageRepository, encode_image
from geodive.comparisons.zoomeye.manifest import load_manifest, sha256_json
from geodive.comparisons.zoomeye.run import prepare as prepare_comparison
from geodive.data.synthetic import build_smoke_evalset
from geodive.descent import load_descent_data
from tests.unit.test_cache_producers import TinyGalleryEncoder


@pytest.fixture
def manifest_inputs(tmp_path):
    evalset = build_smoke_evalset(num_queries=24, seed=42, min_pixel_area=0, gallery_size=None, tile_px=256)
    info = build_image_cache(evalset, TinyGalleryEncoder(device="cpu"), tmp_path / "image", workers=0)
    config = load_compare_config("run/configs/compare_zoomeye_manifest.yaml")
    config = replace(
        config,
        output=str(tmp_path / "cohort.json"),
        parameters={**config.parameters, "cache": str(info.stem), "subset_size": 15},
    )
    return config, load_descent_data(info.stem), evalset


def test_selection_covers_sites_then_caps_then_relaxes(manifest_inputs):
    _, data, evalset = manifest_inputs
    rows = build_manifest.build_parent_rows(data, evalset)
    selection.assign_area_quartiles(rows)
    selection.fold_rare_categories(rows)
    selected, exceptions = selection.select_stratified(rows, size=15, seed=20260817)
    assert selection.select_stratified(rows, size=15, seed=20260817) == (selected, exceptions)
    assert len(set(selected)) == 15
    assert selected == [18, 6, 15, 2, 22, 11, 19, 5, 12, 21, 3, 10, 16, 17, 13]
    assert len({rows[index]["site_id"] for index in selected[:6]}) == 6
    assert set(Counter(rows[index]["site_id"] for index in selected[:12]).values()) == {2}
    assert exceptions == [{"kind": "per_site_cap_relaxed", "selected_before_relaxation": 12, "requested": 15}]
    short, short_exceptions = selection.select_stratified(rows, size=6, seed=20260817)
    assert short == selected[:6] and not short_exceptions
    eligible = list(range(len(rows)))
    first = min(eligible, key=lambda index: hashlib.sha256(f"20260817|{rows[index]['inst_id']}".encode()).hexdigest())
    assert selected[0] == first


def test_selection_balances_marginals_in_greedy_order(manifest_inputs):
    _, data, evalset = manifest_inputs
    rows = build_manifest.build_parent_rows(data, evalset)
    for index, row in enumerate(rows):
        row.update(
            size_frac=(index % 9 + 1) / 100,
            target_depth=index % 3,
            category="building" if index % 4 else f"rare_{index}",
        )
    selection.assign_area_quartiles(rows)
    selection.fold_rare_categories(rows)
    selected, exceptions = selection.select_stratified(rows, size=15, seed=20260817)
    assert selected == [18, 5, 8, 22, 1, 15, 12, 19, 2, 21, 7, 11, 4, 6, 20]
    assert exceptions == [{"kind": "per_site_cap_relaxed", "selected_before_relaxation": 12, "requested": 15}]


def test_area_quartiles_and_rare_categories_are_parent_pool_fields():
    rows = [
        {"target_depth": depth, "size_frac": size, "category": "common" if index < 5 else "rare"}
        for index, (depth, size) in enumerate([(1, 1), (1, 2), (1, 3), (1, 4), (2, 8), (2, 8), (2, 8), (2, 8)])
    ]
    assert selection.assign_area_quartiles(rows) == {"1": [1.75, 2.5, 3.25], "2": [8.0, 8.0, 8.0]}
    assert [row["area_quartile"] for row in rows] == [1, 2, 3, 4, 4, 4, 4, 4]
    assert selection.fold_rare_categories(rows) == {"common": 5, "rare": 3}
    assert [row["category_bucket"] for row in rows] == ["common"] * 5 + ["other_rare"] * 3


def test_manifest_round_trip_and_comparison_preparation(manifest_inputs):
    config, data, evalset = manifest_inputs
    execute(config, "error")
    summary = json.loads(Path(config.output).read_text())
    path = Path(summary["artifacts"]["manifest"])
    header, queries = load_manifest(path)
    assert set(header) == {
        "record_type",
        "selection_seed",
        "subset_size",
        "ordered_queries_sha256",
        "ordered_gallery_sha256",
    }
    assert header["subset_size"] == summary["subset_size"] == 15
    assert header["ordered_gallery_sha256"] == sha256_json(list(data.tree.nodes))
    assert summary["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert summary["stratification"]["exceptions"][0]["kind"] == "per_site_cap_relaxed"
    images = object.__new__(ImageRepository)
    images.tile = lambda tile: encode_image(evalset.fetch_image(evalset.tile_to_row[tile]))
    for index, row in enumerate(queries):
        assert row["subset_index"] == index
        assert (
            images.query_crop(row).sha256
            == encode_image(evalset.crop(evalset.queries[row["parent_pool_index"]])).sha256
        )
    comparison = load_compare_config("run/configs/compare_zoomeye_llava.yaml")
    comparison = replace(
        comparison,
        parameters={
            **comparison.parameters,
            "cache": config.parameters["cache"],
            "manifest": str(path),
            "query_indices": list(range(15)),
            "budget_pcts": [25.0],
        },
    )
    request = prepare_comparison(comparison)
    assert list(request.queries) == queries
    payload = path.read_bytes()
    execute(config, "replace")
    assert path.read_bytes() == payload


def test_manifest_rebuild_uses_cache_sampling_and_crop_metadata(tmp_path):
    evalset = build_smoke_evalset(num_queries=13, seed=9, min_pixel_area=0, gallery_size=None, tile_px=32, depth=2)
    evalset.crop_padding, evalset.min_pad_px, evalset.crop_fill_value = 0.3, 7, (0.2, 0.4, 0.6)
    info = build_image_cache(evalset, TinyGalleryEncoder(device="cpu"), tmp_path / "image", workers=0)
    rebuilt = build_manifest._rebuild_evalset(load_descent_data(info.stem))
    assert rebuilt.query_ids == evalset.query_ids
    assert rebuilt.gallery_ids == evalset.gallery_ids
    assert rebuilt.dataset_options == {"depth": 2}
    for query, expected in zip(rebuilt.queries, evalset.queries):
        assert encode_image(rebuilt.crop(query)).sha256 == encode_image(evalset.crop(expected)).sha256


@pytest.mark.parametrize("field", ["node_ids", "query_ids", "categories", "gt", "size_fracs"])
def test_manifest_rejects_parent_pool_misalignment(manifest_inputs, field):
    _, data, evalset = manifest_inputs
    if field == "node_ids":
        evalset.gallery_ids.reverse()
        expected = "ordered_gallery_sha256"
    elif field in {"query_ids", "categories"}:
        values = list(data.metadata[field])
        values[0] = "different"
        data = replace(data, metadata={**data.metadata, field: values})
        expected = field
    else:
        values = data.arrays[field].copy()
        values[0] += 1
        data = replace(data, arrays={**data.arrays, field: values})
        expected = field
    with pytest.raises(ValueError, match=rf"parameters.cache.{expected}: expected"):
        build_manifest.build_parent_rows(data, evalset)


def test_manifest_rejects_invalid_selection_settings(manifest_inputs):
    config, data, evalset = manifest_inputs
    for field, values in (("subset_size", (0, -1, True, 1.5)), ("selection_seed", (-1, True, 1.5))):
        for value in values:
            with pytest.raises(ValueError, match=rf"parameters.{field}: expected"):
                validate_compare_config(replace(config, parameters={**config.parameters, field: value}))
    with pytest.raises(ValueError, match="parameters.subset_size: expected"):
        build_manifest.evaluate((replace(config, parameters={**config.parameters, "subset_size": 25}), data, evalset))


def test_manifest_output_is_checked_before_reading_inputs(tmp_path):
    config = load_compare_config("run/configs/compare_zoomeye_manifest.yaml")
    config = replace(config, output=str(tmp_path / "cohort.json"))
    (tmp_path / "cohort.manifest.jsonl").write_text("occupied")
    with pytest.raises(FileExistsError, match="output: expected absent for mode error"):
        execute(config, "error")

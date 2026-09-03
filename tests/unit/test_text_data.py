"""Test caption helpers and the text contrastive objective."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from geodive.adapter.text_train import (
    _caption_frame,
    _split_regions,
    _train_epoch,
    symmetric_contrastive_loss,
)
from geodive.data.caption_prompt import caption_prompt
from geodive.data.captions import (
    _caption_item,
    _caption_response_text,
    _context_value,
    _exclusive_key,
    _load_inputs,
    caption_crop,
    landcover_summary,
    merge_caption_shards,
    summarize_tags,
)
from geodive.data.text_context import _world_cover_index


def test_caption_prompt_places_fixed_rules_before_hidden_context() -> None:
    prompt = caption_prompt("suburban", "60% built-up", "building=house")
    assert prompt.startswith("Describe what is visible")
    assert "Never write \"possibly\"" in prompt
    assert "possibly next to a railway" in prompt
    assert prompt.endswith("tags \u2248 building=house.\n")


def test_caption_crop_uses_rectangular_thirty_percent_with_sixteen_pixel_floor() -> None:
    image = np.arange(256 * 256, dtype=np.int32).reshape(256, 256)
    crop = caption_crop(image, [100, 100, 110, 120])
    assert crop is not None and crop.shape == (52, 42)
    np.testing.assert_array_equal(crop, image[84:136, 84:126])


def test_safe_tags_and_landcover_context_are_stable() -> None:
    vocabulary = {0: ("name", "private"), 1: ("building", "house"), 2: ("roof:shape", "gable")}
    assert summarize_tags(np.asarray([0, 2, 1]), vocabulary) == "building=house, roof:shape=gable"
    histogram = np.zeros(11); histogram[[0, 4, 7]] = [0.25, 0.6, 0.15]
    assert landcover_summary(histogram) == "60% built-up, 25% tree cover, 15% water"


def test_duplicate_anchor_negatives_are_masked_symmetrically() -> None:
    scores = torch.tensor([[2.0, 100.0], [100.0, 2.0]], requires_grad=True)
    masked = symmetric_contrastive_loss(scores, ["same", "same"])
    unmasked = symmetric_contrastive_loss(scores, ["left", "right"])
    assert masked.item() == 0.0 and unmasked.item() > 90.0
    masked.backward()


def test_text_training_rejects_empty_validation_and_zero_batches() -> None:
    frame = pd.DataFrame({"region_id": ["a", "b"]})
    split_config = SimpleNamespace(
        data=SimpleNamespace(validation_regions=0), run_seed=0,
    )
    with pytest.raises(ValueError, match="validation_regions: expected positive"):
        _split_regions(split_config, frame)
    train_config = SimpleNamespace(trainer=SimpleNamespace(batch_size=3))
    with pytest.raises(ValueError, match="training rows: expected at least one batch"):
        _train_epoch(None, frame, np.empty(0), None, train_config, None, None)


def test_world_cover_index_is_scoped_to_its_root(tmp_path: Path, monkeypatch) -> None:
    class Raster:
        bounds = SimpleNamespace(left=0, bottom=0, right=1, top=1)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    (left / "left.tif").touch()
    (right / "right.tif").touch()
    monkeypatch.setitem(sys.modules, "rasterio", SimpleNamespace(open=lambda _path: Raster()))
    _world_cover_index.cache_clear()
    assert _world_cover_index(str(left))[0][-1].endswith("left.tif")
    assert _world_cover_index(str(right))[0][-1].endswith("right.tif")


def test_world_cover_index_rejects_an_empty_root(tmp_path: Path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    _world_cover_index.cache_clear()
    with pytest.raises(ValueError, match="landcover_root: expected at least one .tif"):
        _world_cover_index(str(root))


def test_caption_manifest_requires_one_label_per_instance(tmp_path: Path) -> None:
    manifest = tmp_path / "sample.json"
    manifest.write_text(json.dumps({"inst_ids": [1, 2]}))
    config = SimpleNamespace(
        sample_manifest=str(manifest),
        shard=SimpleNamespace(index=0, count=1),
    )
    with pytest.raises(
        ValueError, match="sample_manifest.labels: expected 2 values, got None"
    ):
        _load_inputs(config)


def test_caption_item_rejects_ambiguous_imagery_rows() -> None:
    packed = {
        "anchor_zoom": np.asarray([1]), "anchor_x": np.asarray([2]),
        "anchor_y": np.asarray([3]), "tag_ids_ptr": np.asarray([0, 0]),
        "tag_ids": np.asarray([], dtype=np.int64),
    }
    inputs = (packed, {}, {}, {"1_2_3": [4, 5]}, [], {})
    with pytest.raises(ValueError, match=r"tiles\.1_2_3\.hf_indices: expected at most one"):
        _caption_item(inputs, (0, "label"), SimpleNamespace())


def test_caption_response_requires_text_attribute() -> None:
    with pytest.raises(
        ValueError, match=r"caption_response\[17\]: expected \.text attribute"
    ):
        _caption_response_text(object(), 17)
    assert _caption_response_text(SimpleNamespace(text="  "), 17) == "<unparseable>"


def test_caption_merge_rejects_duplicate_identities(tmp_path: Path) -> None:
    first, second = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pd.DataFrame({"inst_local_id": [1], "caption": ["a"]}).to_parquet(first)
    pd.DataFrame({"inst_local_id": [1], "caption": ["b"]}).to_parquet(second)
    config = SimpleNamespace(
        inputs=(str(first), str(second)), identity_column="inst_local_id",
        output=str(tmp_path / "merged.parquet"),
    )
    with pytest.raises(ValueError, match="expected unique identities"):
        merge_caption_shards(config, "error")


def test_caption_context_requires_exactly_one_legacy_key() -> None:
    context = {
        "smod_class": np.asarray([21]),
        "wc_hist": np.zeros((1, 11)),
        "worldcover_hist": np.zeros((1, 11)),
    }
    with pytest.raises(ValueError, match="context.landcover_key: expected exactly one"):
        _context_value(context, 0)
    with pytest.raises(ValueError, match="context.landcover_key: expected exactly one"):
        _context_value({"smod_class": np.asarray([21])}, 0)
    with pytest.raises(ValueError, match="context.identity_key: expected exactly one"):
        _exclusive_key(
            {"tile_ids": np.asarray([]), "node_ids": np.asarray([])},
            ("tile_ids", "node_ids"), "context.identity_key",
        )
    with pytest.raises(ValueError, match="context.identity_key: expected exactly one"):
        _exclusive_key({}, ("tile_ids", "node_ids"), "context.identity_key")


def test_text_training_rejects_ambiguous_tile_rows(tmp_path: Path) -> None:
    captions = tmp_path / "captions.parquet"
    tiles = tmp_path / "tiles.parquet"
    pd.DataFrame({
        "caption": ["clear building"], "anchor_tile_id": ["1_2_3"],
        "region_id": [0],
    }).to_parquet(captions)
    pd.DataFrame({
        "tile_id": ["1_2_3"], "hf_indices": [[4, 5]],
    }).to_parquet(tiles)
    config = SimpleNamespace(
        data=SimpleNamespace(
            captions=str(captions), tiles=str(tiles), min_words=1,
            max_captions=10,
        ),
        run_seed=0,
    )
    with pytest.raises(ValueError, match=r"tiles\.1_2_3\.hf_indices: expected at most one"):
        _caption_frame(config)

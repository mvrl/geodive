"""Test caption helpers and the text contrastive objective."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from geodive.adapter.text_train import _split_regions, _train_epoch, symmetric_contrastive_loss
from geodive.data.caption_prompt import caption_prompt
from geodive.data.captions import caption_crop, landcover_summary, summarize_tags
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

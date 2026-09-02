"""Test caption helpers and the text contrastive objective."""

from __future__ import annotations

import numpy as np
import torch

from geodive.adapter.text_train import symmetric_contrastive_loss
from geodive.data.caption_prompt import caption_prompt
from geodive.data.captions import caption_crop, landcover_summary, summarize_tags


def test_caption_prompt_places_fixed_rules_before_hidden_context() -> None:
    prompt = caption_prompt("suburban", "60% built-up", "building=house")
    assert prompt.startswith("Describe what is visible")
    assert "Never write \"possibly\"" in prompt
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

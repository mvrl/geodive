"""Test text training inputs and the contrastive objective."""

from __future__ import annotations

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


def test_duplicate_anchor_negatives_are_masked_symmetrically() -> None:
    scores = torch.tensor([[2.0, 100.0], [100.0, 2.0]], requires_grad=True)
    masked = symmetric_contrastive_loss(scores, ["same", "same"])
    unmasked = symmetric_contrastive_loss(scores, ["left", "right"])
    assert masked.item() == 0.0 and unmasked.item() > 90.0
    masked.backward()


def test_text_training_rejects_empty_validation_and_zero_batches() -> None:
    frame = pd.DataFrame({"region_id": ["a", "b"]})
    split_config = SimpleNamespace(
        data=SimpleNamespace(validation_regions=0),
        run_seed=0,
    )
    with pytest.raises(ValueError, match="validation_regions: expected positive"):
        _split_regions(split_config, frame)
    train_config = SimpleNamespace(trainer=SimpleNamespace(batch_size=3))
    with pytest.raises(ValueError, match="training rows: expected at least one batch"):
        _train_epoch(None, frame, np.empty(0), None, train_config, None, None)


def test_text_training_rejects_ambiguous_tile_rows(tmp_path: Path) -> None:
    captions = tmp_path / "captions.parquet"
    tiles = tmp_path / "tiles.parquet"
    pd.DataFrame(
        {
            "caption": ["clear building"],
            "anchor_tile_id": ["1_2_3"],
            "region_id": [0],
        }
    ).to_parquet(captions)
    pd.DataFrame(
        {
            "tile_id": ["1_2_3"],
            "hf_indices": [[4, 5]],
        }
    ).to_parquet(tiles)
    config = SimpleNamespace(
        data=SimpleNamespace(
            captions=str(captions),
            tiles=str(tiles),
            min_words=1,
            max_captions=10,
        ),
        run_seed=0,
    )
    with pytest.raises(ValueError, match=r"tiles\.1_2_3\.hf_indices: expected at most one"):
        _caption_frame(config)

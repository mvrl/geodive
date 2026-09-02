"""Test cache encoding order independently of cache identity."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from geodive.cache.image import encode_gallery, encode_queries
from geodive.data.evalset import Dense20KEvalSet, ImageQuery


def _evalset() -> Dense20KEvalSet:
    gallery_ids = ["10_0_2", "10_0_0", "10_0_1"]
    gallery_rows = [2, 0, 1]
    images = [Image.fromarray(np.full((4, 4, 3), row, np.uint8)) for row in range(3)]
    queries = [
        ImageQuery(index, tile, np.array([0, 0, 256, 256]), 0.1, "other")
        for index, tile in enumerate(gallery_ids)
    ]
    return Dense20KEvalSet(
        gallery_ids, gallery_rows, queries, images.__getitem__,
        {tile: row for tile, row in zip(gallery_ids, gallery_rows, strict=True)},
        crop_padding=0.0, min_pad_px=0,
    )


def test_gallery_and_queries_encode_in_source_row_order_then_restore() -> None:
    evalset = _evalset()
    seen: list[int] = []

    def preprocess(image: Image.Image) -> torch.Tensor:
        return torch.tensor([np.asarray(image)[0, 0, 0]], dtype=torch.float32)

    def encode(batch: torch.Tensor) -> torch.Tensor:
        seen.extend(int(value) for value in batch[:, 0])
        return batch

    gallery = encode_gallery(evalset, preprocess, encode, batch_size=2, workers=0)
    assert seen == [0, 1, 2]
    assert torch.equal(gallery[:, 0], torch.tensor([2.0, 0.0, 1.0]))
    seen.clear()
    queries = encode_queries(evalset, preprocess, encode, batch_size=2, workers=0)
    assert seen == [0, 1, 2]
    assert torch.equal(queries[:, 0], torch.tensor([2.0, 0.0, 1.0]))

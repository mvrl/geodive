"""Test cache encoding order independently of cache identity."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from geodive.cache.image import build_image_cache, encode_gallery, encode_queries
from geodive.data.gallery import EvalSet, ImageQuery


def _evalset() -> EvalSet:
    gallery_ids = ["1_0_1", "0_0_0", "1_0_0"]
    gallery_rows = [2, 0, 1]
    images = [Image.fromarray(np.full((4, 4, 3), row, np.uint8)) for row in range(3)]
    queries = [
        ImageQuery(index, tile, np.array([0, 0, 256, 256]), 0.1, "other") for index, tile in enumerate(gallery_ids)
    ]
    return EvalSet(
        gallery_ids,
        gallery_rows,
        queries,
        images.__getitem__,
        {tile: row for tile, row in zip(gallery_ids, gallery_rows, strict=True)},
        None,
        0,
        0,
        None,
        4,
        "disabled",
        crop_padding=0.0,
        min_pad_px=0,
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


class _Encoder:
    name = "fixture:weights-a"

    @staticmethod
    def preprocess(image: Image.Image) -> torch.Tensor:
        value = float(np.asarray(image)[0, 0, 0]) + 1.0
        return torch.tensor([value, 1.0])

    @staticmethod
    def encode(batch: torch.Tensor, role: str = "query") -> torch.Tensor:
        del role
        return torch.nn.functional.normalize(batch, dim=-1)


def test_image_cache_resume_binds_encoder_and_every_crop_setting(tmp_path) -> None:
    evalset = _evalset()
    stem = tmp_path / "cache"
    info = build_image_cache(evalset, _Encoder(), stem, batch_size=2, workers=0)
    assert info.metadata["query_crop"] == {
        "crop_padding": 0.0,
        "min_pad_px": 0,
        "crop_fill_value": [0.43, 0.411, 0.296],
    }
    assert info.metadata["evalset_sampling"] == {
        "num_queries": None,
        "seed": 0,
        "min_pixel_area": 0,
        "gallery_size": None,
    }
    assert info.metadata["tile_px"] == 4
    assert info.metadata["categories_source"] == "disabled"
    build_image_cache(evalset, _Encoder(), stem, batch_size=2, workers=0, mode="resume")
    evalset.min_pad_px = 1
    with pytest.raises(ValueError, match="cache identity"):
        build_image_cache(evalset, _Encoder(), stem, mode="resume")
    evalset.min_pad_px = 0
    evalset.crop_fill_value = (0.5, 0.4, 0.3)
    with pytest.raises(ValueError, match="cache identity"):
        build_image_cache(evalset, _Encoder(), stem, mode="resume")
    evalset.crop_fill_value = (0.430, 0.411, 0.296)
    changed = _Encoder()
    changed.name = "fixture:weights-b"
    with pytest.raises(ValueError, match="cache identity"):
        build_image_cache(evalset, changed, stem, mode="resume")


def test_a_cache_records_its_dataset_and_refuses_to_resume_against_another(tmp_path) -> None:
    """Cache identity binds each artifact to its dataset."""
    evalset = _evalset()
    evalset.name = "my_tiles"
    stem = tmp_path / "cache"
    info = build_image_cache(evalset, _Encoder(), stem, batch_size=2, workers=0)
    assert info.metadata["dataset"] == "my_tiles"

    build_image_cache(evalset, _Encoder(), stem, batch_size=2, workers=0, mode="resume")
    evalset.name = "other_tiles"
    with pytest.raises(ValueError, match="cache identity"):
        build_image_cache(evalset, _Encoder(), stem, mode="resume")


def test_the_cache_runner_reads_the_dataset_directory_the_config_names(tmp_path, monkeypatch) -> None:
    """The configured dataset selects its directory below the data root."""
    from geodive.cache.runner import _evalset
    from geodive.cache.config import BatchOptions, CacheConfig
    from geodive.adapter.config import CropOptions

    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("GEODIVE_CKPT_ROOT", str(tmp_path / "ckpt"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "results"))

    def _config(dataset: str) -> CacheConfig:
        return CacheConfig(
            run_id="cache-image",
            output="caches/image",
            device="cpu",
            run_seed=0,
            mode="image",
            encoder="released/example.ckpt",
            dataset=dataset,
            num_queries=5000,
            seed=42,
            min_pixel_area=300,
            gallery_size=None,
            tile_px=256,
            tag_vocab="instances/tag_vocab.pt",
            crop=CropOptions(padding=0.15, min_pixels=4),
            batch=BatchOptions(size=8, workers=0),
            source_cache="caches/image",
        )

    with pytest.raises(ValueError, match="got 'my_tiles'"):
        _evalset(_config("my_tiles"))
    with pytest.raises(ValueError, match="got 'dense20k'"):
        _evalset(_config("dense20k"))


def test_a_dataset_directory_in_the_documented_layout_loads(tmp_path, monkeypatch) -> None:
    """The layout the README publishes is enough to evaluate somebody's own tiles."""
    from datasets import Dataset, Features, Image as HFImage, Value
    from PIL import Image

    from geodive.cache.runner import _evalset
    from geodive.cache.config import BatchOptions, CacheConfig
    from geodive.adapter.config import CropOptions

    locations, sites = [], []
    for site in range(3):
        anchor = 100 + site
        locations.append(f"10_{anchor}_{anchor}")
        sites.append(f"s{site}")
        for dx in range(2):
            for dy in range(2):
                locations.append(f"11_{2 * anchor + dx}_{2 * anchor + dy}")
                sites.append(f"s{site}")
    dataset = tmp_path / "my_tiles"
    (dataset / "instances").mkdir(parents=True)
    Dataset.from_dict(
        {
            "location": locations,
            "site_id": sites,
            "image": [Image.new("RGB", (32, 32), (index, 0, 0)) for index in range(len(locations))],
        },
        features=Features(
            {
                "location": Value("string"),
                "site_id": Value("string"),
                "image": HFImage(),
            }
        ),
    ).save_to_disk(str(dataset / "imagery"))
    np.savez(
        dataset / "instances/inst_metadata.npz",
        pixel_area_at_anchor=np.asarray([400] * 4),
        anchor_zoom=np.asarray([11] * 4),
        anchor_x=np.asarray([200, 201, 202, 203]),
        anchor_y=np.asarray([200, 201, 202, 203]),
        bbox_px=np.asarray([[4, 4, 28, 28]] * 4, dtype=np.float32),
    )
    monkeypatch.setenv("GEODIVE_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("GEODIVE_CKPT_ROOT", str(tmp_path / "ckpt"))
    monkeypatch.setenv("GEODIVE_RESULTS_ROOT", str(tmp_path / "results"))
    evalset = _evalset(
        CacheConfig(
            run_id="cache-image",
            output="caches/image",
            device="cpu",
            run_seed=0,
            mode="image",
            encoder="released/example.ckpt",
            dataset="my_tiles",
            num_queries=4,
            seed=42,
            min_pixel_area=300,
            gallery_size=None,
            tile_px=32,
            tag_vocab=None,
            crop=CropOptions(padding=0.15, min_pixels=4),
            batch=BatchOptions(size=8, workers=0),
            source_cache="caches/image",
        )
    )
    assert evalset.name == "my_tiles"
    assert [query.target_id for query in evalset.queries] == [
        "11_200_200",
        "11_201_201",
        "11_202_202",
        "11_203_203",
    ]
    assert evalset.gallery_ids == sorted(locations)


def test_image_cache_rejects_a_flat_gallery_before_encoding(tmp_path) -> None:
    gallery_ids = ["1_0_0", "1_0_1"]
    images = [Image.new("RGB", (8, 8)) for _ in gallery_ids]
    queries = [ImageQuery(0, gallery_ids[0], np.array([0, 0, 8, 8]), 1.0, "other")]
    evalset = EvalSet(
        gallery_ids,
        [0, 1],
        queries,
        images.__getitem__,
        dict(zip(gallery_ids, range(2))),
        None,
        0,
        0,
        None,
        8,
        "disabled",
    )
    with pytest.raises(
        ValueError,
        match=r"no parent tiles present.*2 tiles without parents",
    ):
        build_image_cache(evalset, _Encoder(), tmp_path / "flat", workers=0)
    assert not (tmp_path / "flat.npz").exists()

"""Verify training rows and deterministic evaluation-set identities."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from geodive.cache.config import DataConfig, load_cache_config
from geodive.data.gallery import build_evalset, load_tiled_imagery
from geodive.data.instances import Git10MInstanceDataset, InstanceOptions, instance_collate
from geodive.data.runner import execute as validate_data

ROOT = Path(__file__).parents[2]


class TinyImagery:
    """Provide row and column access like a datasets Dataset."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self.rows]
        return self.rows[int(key)]


def _metadata(path: Path, locations: list[str]) -> None:
    coordinates = [tuple(map(int, location.split("_"))) for location in locations]
    np.savez(
        path,
        pixel_area_at_anchor=np.asarray([400 + index for index in range(len(locations))]),
        anchor_zoom=np.asarray([value[0] for value in coordinates]),
        anchor_x=np.asarray([value[1] for value in coordinates]),
        anchor_y=np.asarray([value[2] for value in coordinates]),
        bbox_px=np.tile(np.asarray([[32, 48, 160, 192]], np.float32), (len(locations), 1)),
        tag_ids=np.asarray([0] * len(locations), np.int64),
        tag_ids_ptr=np.arange(len(locations) + 1, dtype=np.int64),
    )


def test_evalset_builder_preserves_query_and_complete_site_order(tmp_path: Path) -> None:
    locations = ["10_1_1", "11_2_2", "11_2_3", "10_5_5", "11_10_10"]
    sites = ["a", "a", "a", "b", "b"]
    rows = [
        {"location": tile, "site_id": site, "image": Image.new("RGB", (256, 256), (index, 0, 0))}
        for index, (tile, site) in enumerate(zip(locations, sites, strict=True))
    ]
    metadata = tmp_path / "instances.npz"
    vocabulary = tmp_path / "tags.pt"
    _metadata(metadata, ["11_2_2", "11_10_10"])
    torch.save({("building", "yes"): 0}, vocabulary)
    evalset = build_evalset(
        TinyImagery(rows),
        metadata,
        tag_vocab=vocabulary,
        num_queries=None,
        seed=42,
        min_pixel_area=300,
        gallery_size=None,
        tile_px=256,
    )
    assert evalset.query_ids == [0, 1]
    assert evalset.categories == ["building", "building"]
    assert evalset.gallery_ids == sorted(locations)
    assert evalset.target_ids == ["11_2_2", "11_10_10"]
    np.testing.assert_allclose(evalset.size_fracs, np.asarray([400, 401]) / 256**2)
    assert evalset.crop(evalset.queries[0]).width == evalset.crop(evalset.queries[0]).height


def test_tiled_imagery_rejects_missing_local_path(tmp_path: Path) -> None:
    missing = tmp_path / "missing-dataset"
    with pytest.raises(ValueError, match=f"imagery: expected existing local path, got {missing}"):
        load_tiled_imagery(missing)


def test_evalset_builder_rejects_duplicate_imagery_locations(tmp_path: Path) -> None:
    imagery = TinyImagery(
        [
            {"location": "1_0_0", "site_id": "a", "image": Image.new("RGB", (8, 8))},
            {"location": "1_0_0", "site_id": "a", "image": Image.new("RGB", (8, 8))},
        ]
    )
    with pytest.raises(ValueError, match="imagery.location: expected unique tile ids"):
        build_evalset(
            imagery,
            tmp_path / "unused.npz",
            tag_vocab=None,
            num_queries=None,
            seed=42,
            min_pixel_area=300,
            gallery_size=None,
            tile_px=8,
        )


def test_evalset_builder_requires_tag_arrays_with_vocabulary(tmp_path: Path) -> None:
    metadata = tmp_path / "instances.npz"
    np.savez(
        metadata,
        pixel_area_at_anchor=np.asarray([400]),
        anchor_zoom=np.asarray([1]),
        anchor_x=np.asarray([0]),
        anchor_y=np.asarray([0]),
        bbox_px=np.asarray([[1, 1, 7, 7]], np.float32),
    )
    vocabulary = tmp_path / "tags.pt"
    torch.save({("building", "yes"): 0}, vocabulary)
    imagery = TinyImagery(
        [
            {"location": "1_0_0", "site_id": "a", "image": Image.new("RGB", (8, 8))},
        ]
    )
    with pytest.raises(ValueError, match="expected tag arrays with tag_vocab"):
        build_evalset(
            imagery,
            metadata,
            tag_vocab=vocabulary,
            num_queries=None,
            seed=42,
            min_pixel_area=1,
            gallery_size=None,
            tile_px=8,
        )


def test_evalset_builder_rejects_degenerate_sampled_boxes(tmp_path: Path) -> None:
    metadata = tmp_path / "instances.npz"
    np.savez(
        metadata,
        pixel_area_at_anchor=np.asarray([400]),
        anchor_zoom=np.asarray([1]),
        anchor_x=np.asarray([0]),
        anchor_y=np.asarray([0]),
        bbox_px=np.asarray([[2, 2, 2, 7]], np.float32),
    )
    imagery = TinyImagery(
        [
            {"location": "1_0_0", "site_id": "a", "image": Image.new("RGB", (8, 8))},
        ]
    )
    with pytest.raises(ValueError, match="got 1 degenerate rows"):
        build_evalset(
            imagery,
            metadata,
            tag_vocab=None,
            num_queries=None,
            seed=42,
            min_pixel_area=1,
            gallery_size=None,
            tile_px=8,
        )


def test_evalset_builder_requires_configured_vocabulary_to_exist(tmp_path: Path) -> None:
    imagery = TinyImagery(
        [
            {"location": "1_0_0", "site_id": "a", "image": Image.new("RGB", (8, 8))},
        ]
    )
    with pytest.raises(ValueError, match="tag_vocab: expected existing file or explicit null"):
        build_evalset(
            imagery,
            tmp_path / "instances.npz",
            tag_vocab="instances/missing.pt",
            num_queries=None,
            seed=42,
            min_pixel_area=1,
            gallery_size=None,
            tile_px=8,
        )


def test_evalset_builder_rejects_an_enabled_vocab_with_no_tier1_hits(
    tmp_path: Path,
) -> None:
    metadata = tmp_path / "instances.npz"
    _metadata(metadata, ["1_0_0"])
    vocabulary = tmp_path / "tags.pt"
    torch.save({("custom", "thing"): 0}, vocabulary)
    imagery = TinyImagery(
        [
            {"location": "1_0_0", "site_id": "a", "image": Image.new("RGB", (8, 8))},
        ]
    )
    with pytest.raises(ValueError, match=r"categories: expected.*got 0 of 1 queries"):
        build_evalset(
            imagery,
            metadata,
            tag_vocab=vocabulary,
            num_queries=None,
            seed=42,
            min_pixel_area=1,
            gallery_size=None,
            tile_px=8,
        )


def test_evalset_builder_uses_and_validates_configured_tile_px(tmp_path: Path) -> None:
    metadata = tmp_path / "instances.npz"
    np.savez(
        metadata,
        pixel_area_at_anchor=np.asarray([400]),
        anchor_zoom=np.asarray([1]),
        anchor_x=np.asarray([0]),
        anchor_y=np.asarray([0]),
        bbox_px=np.asarray([[1, 1, 7, 7]], np.float32),
    )
    imagery = TinyImagery(
        [
            {"location": "1_0_0", "site_id": "a", "image": Image.new("RGB", (8, 8))},
        ]
    )
    evalset = build_evalset(
        imagery,
        metadata,
        tag_vocab=None,
        num_queries=None,
        seed=42,
        min_pixel_area=1,
        gallery_size=None,
        tile_px=16,
    )
    assert evalset.size_fracs.tolist() == [400 / 256]
    with pytest.raises(
        ValueError,
        match=r"imagery.image\[1_0_0\]: expected 16x16 pixels, got 8x8",
    ):
        evalset.fetch_image(0)


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"num_queries": 0}, "num_queries"),
        ({"min_pixel_area": -1}, "min_pixel_area"),
        ({"gallery_size": 0}, "gallery_size"),
        ({"tile_px": 0}, "tile_px"),
    ],
)
def test_evalset_builder_rejects_invalid_explicit_options(
    tmp_path: Path,
    kwargs: dict,
    field: str,
) -> None:
    values = {
        "tag_vocab": None,
        "num_queries": None,
        "seed": 42,
        "min_pixel_area": 1,
        "gallery_size": None,
        "tile_px": 8,
    }
    values.update(kwargs)
    with pytest.raises(ValueError, match=rf"^{field}: expected"):
        build_evalset(TinyImagery([]), tmp_path / "missing.npz", **values)


def test_instance_rows_resolve_split_crop_and_collate(tmp_path: Path) -> None:
    locations = ["11_2_2", "11_2_3", "11_3_2"]
    metadata = tmp_path / "instances.npz"
    index_path = tmp_path / "location.pkl"
    split_path = tmp_path / "split.json"
    _metadata(metadata, locations)
    index_path.write_bytes(pickle.dumps({tile: [row] for row, tile in enumerate(locations)}))
    split_path.write_text(json.dumps({"train_caption_ids": [0, 1, 2]}))
    imagery = TinyImagery([{"image": Image.new("RGB", (256, 256), (row * 20, 4, 8))} for row in range(len(locations))])
    options = InstanceOptions(
        imagery="unused",
        metadata="unused",
        location_index="unused",
        spatial_split="unused",
        spatial_split_key="train_caption_ids",
        target_mode="anchor",
        min_pixel_area=10,
        min_anchor_zoom=10,
        max_anchor_zoom=18,
        val_ratio=0.1,
        split_seed=42,
        max_train_samples=None,
        max_val_samples=None,
    )
    dataset = Git10MInstanceDataset(
        metadata,
        imagery,
        index_path,
        split_path,
        options,
        split="all",
        backbone="facebook/dinov3-vitl16-pretrain-sat493m",
        crop_padding=0.15,
        crop_min_pixels=4,
        image_size=32,
    )
    batch = instance_collate([dataset[0], dataset[1]])
    assert batch["image"].shape == (2, 3, 32, 32)
    assert batch["query_image"].shape == (2, 3, 32, 32)
    assert batch["location"] == locations[:2]
    assert torch.equal(batch["instance_id"], torch.tensor([0, 1]))
    assert set(dataset[0]) == {"image", "query_image", "location", "instance_id"}
    assert set(batch) == {"image", "query_image", "location", "instance_id"}


def test_parent_target_uses_anchor_only_as_crop_source(tmp_path: Path) -> None:
    metadata = tmp_path / "instances.npz"
    index_path = tmp_path / "location.pkl"
    split_path = tmp_path / "split.json"
    _metadata(metadata, ["2_2_2"])
    index_path.write_bytes(pickle.dumps({"2_2_2": [0], "1_1_1": [1]}))
    split_path.write_text(json.dumps({"train_caption_ids": [0]}))
    imagery = TinyImagery(
        [
            {"image": Image.new("RGB", (256, 256), (240, 0, 0))},
            {"image": Image.new("RGB", (256, 256), (0, 0, 240))},
        ]
    )
    options = InstanceOptions(
        imagery="unused",
        metadata="unused",
        location_index="unused",
        spatial_split="unused",
        spatial_split_key="train_caption_ids",
        target_mode="parent",
        min_pixel_area=10,
        min_anchor_zoom=1,
        max_anchor_zoom=18,
        val_ratio=0.1,
        split_seed=42,
        max_train_samples=None,
        max_val_samples=None,
    )
    dataset = Git10MInstanceDataset(
        metadata,
        imagery,
        index_path,
        split_path,
        options,
        split="all",
        backbone="facebook/dinov3-vitl16-pretrain-sat493m",
        crop_padding=0.15,
        crop_min_pixels=4,
        image_size=32,
    )
    row = dataset[0]
    assert row["location"] == "1_1_1"
    assert not torch.equal(row["image"], row["query_image"])


def test_data_validation_opens_the_instance_metadata_schema() -> None:
    config = load_cache_config(ROOT / "run/configs/data_validate.yaml")
    assert isinstance(config, DataConfig)
    metadata = Path(config.datasets.instance_metadata)
    metadata.parent.mkdir(parents=True)
    np.savez(metadata, anchor_zoom=np.asarray([10]))
    with pytest.raises(ValueError, match="instances.metadata: expected keys"):
        validate_data(config, "error")


def test_synthetic_cache_dispatch_preserves_images_and_order() -> None:
    from geodive.data import gallery, synthetic

    config = load_cache_config(ROOT / "run/configs/cache_smoke_deep.yaml")
    factory = gallery.cache_evalset_factory(config.dataset)
    actual = factory(config)
    expected = synthetic.build_smoke_evalset(
        num_queries=config.num_queries,
        seed=config.seed,
        min_pixel_area=config.min_pixel_area,
        gallery_size=config.gallery_size,
        tile_px=config.tile_px,
        depth=config.dataset_options["depth"],
    )
    assert actual.gallery_ids == expected.gallery_ids
    assert actual.query_ids == expected.query_ids
    for row in actual.gallery_rows:
        np.testing.assert_array_equal(actual.fetch_image(row), expected.fetch_image(row))


def test_unregistered_dataset_uses_directory_resolution(monkeypatch) -> None:
    from geodive.data import gallery
    from geodive.cache.runner import _evalset

    monkeypatch.delitem(gallery.CACHE_EVALSET_FACTORIES, "smoke")
    assert gallery.cache_evalset_factory("smoke") is None
    config = load_cache_config(ROOT / "run/configs/cache_smoke.yaml")
    with pytest.raises(ValueError, match="dataset: expected a registered dataset or a directory name, got 'smoke'"):
        _evalset(config)
    assert gallery.cache_evalset_factory("my_tiles") is None


def test_registered_dataset_resolves_at_config_load_and_execution(tmp_path, monkeypatch) -> None:
    import yaml
    from geodive.cache.runner import _evalset
    from geodive.data import gallery

    calls = []
    monkeypatch.setitem(gallery.CACHE_EVALSET_FACTORIES, "fixture/forest", lambda config: config.seed)
    monkeypatch.setitem(gallery.CACHE_DATASET_VALIDATORS, "fixture/forest", lambda options: calls.append(dict(options)))
    raw = yaml.safe_load((ROOT / "run/configs/cache_smoke.yaml").read_text())
    raw.update(dataset="fixture/forest", dataset_options={"width": 4})
    path = tmp_path / "registered.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = load_cache_config(path)
    assert calls == [{"width": 4}]
    assert _evalset(config) == config.seed
    assert calls == [{"width": 4}, {"width": 4}]

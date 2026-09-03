"""Test bound and patch cache schemas against external and synthetic files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from geodive.cache.schema import CacheExpectation, validate_bound_cache, validate_patch_cache


@pytest.mark.reference
def test_real_bound_cache_is_read_without_conversion(bound_cache_stem: Path) -> None:
    expected = CacheExpectation(
        modality="image",
        dataset="dense20k",
        encoder="checkpoint:cropmid_final.sanitized:facebook/dinov3-vitl16-pretrain-sat493m",
        crop={"crop_padding": 0.15},
    )
    info = validate_bound_cache(bound_cache_stem, expected)
    assert info.shapes["node_emb"] == (20608, 1024)
    assert info.shapes["query_emb"] == (5000, 1024)
    assert info.shapes["gap"] == (15365,)
    assert info.dtypes["node_emb"] == "float32"
    assert len(info.identity) == 64


def _write_bound_cache(stem: Path) -> None:
    arrays = {
        "node_emb": np.zeros((3, 2), np.float32),
        "query_emb": np.zeros((2, 2), np.float32),
        "gt": np.array([0, 2], np.int64),
        "size_fracs": np.array([0.1, 0.2], np.float32),
        "anc_idx": np.array([0, 1], np.int64),
        "gap": np.array([0.2, 0.3], np.float32),
        "query_idx": np.array([0, 1], np.int64),
        "target_score": np.array([0.4, 0.5], np.float32),
        "dzoom": np.array([1, 2], np.int64),
    }
    np.savez(stem.with_suffix(".npz"), **arrays)
    metadata = {
        "schema_version": 1,
        "modality": "image",
        "node_ids": ["1_0_0", "2_0_0", "2_0_1"],
        "dataset": "tiny",
        "encoder": "tiny-encoder",
        "categories": ["a", "b"],
        "n_queries": 2,
        "n_gap_rows": 2,
        "query_crop": {"crop_padding": 0.15, "min_pixels": 4},
        "source": {"dataset_revision": "fixture"},
    }
    stem.with_suffix(".json").write_text(json.dumps(metadata))


def test_patch_cache_checks_identity_shape_crop_and_source(tmp_path: Path) -> None:
    bound_stem = tmp_path / "bound"
    patch_stem = tmp_path / "patch"
    _write_bound_cache(bound_stem)
    expected = CacheExpectation(
        modality="image",
        dataset="tiny",
        encoder="tiny-encoder",
        crop={"crop_padding": 0.15, "min_pixels": 4},
        source={"dataset_revision": "fixture"},
    )
    bound = validate_bound_cache(bound_stem, expected)
    np.save(patch_stem.with_suffix(".gallery.npy"), np.zeros((3, 4, 2), np.float16))
    np.save(patch_stem.with_suffix(".query.npy"), np.zeros((2, 4, 2), np.float16))
    patch_stem.with_suffix(".patch.json").write_text(
        json.dumps({
            "modality": "image_patches", "bound_identity": bound.identity,
            "source": "fixture",
        })
    )
    patches = validate_patch_cache(
        patch_stem,
        bound,
        expected_patches=4,
        expected_source="fixture",
    )
    assert patches.gallery_shape == (3, 4, 2)
    assert patches.query_shape == (2, 4, 2)
    with pytest.raises(ValueError, match="source"):
        validate_patch_cache(patch_stem, bound, expected_source="other")


def test_bound_cache_rejects_unsupported_link_mode(tmp_path: Path) -> None:
    stem = tmp_path / "bound"
    _write_bound_cache(stem)
    metadata = json.loads(stem.with_suffix(".json").read_text())
    metadata["link_mode"] = "nearest"
    stem.with_suffix(".json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="link_mode"):
        validate_bound_cache(stem)

"""Test bound and patch cache schemas against external and synthetic files."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from geodive.cache.patches import build_patch_cache
from geodive.cache.schema import (
    BoundCacheInfo,
    CacheExpectation,
    validate_bound_cache,
    validate_patch_cache,
)
from geodive.data.gallery import EvalSet, ImageQuery
from geodive.rerank.maxsim import load_patch_cache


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
    np.save(patch_stem.with_suffix(".gallery.npy"), np.tile(np.array([1, 0], np.float16), (3, 4, 1)))
    np.save(patch_stem.with_suffix(".query.npy"), np.tile(np.array([1, 0], np.float16), (2, 4, 1)))
    patch_stem.with_suffix(".patch.json").write_text(
        json.dumps(
            {
                "modality": "image_patches",
                "bound_identity": bound.identity,
                "source": "fixture",
            }
        )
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


def test_bound_cache_content_identity_hashes_arrays(tmp_path: Path) -> None:
    stem = tmp_path / "bound"
    _write_bound_cache(stem)
    first = validate_bound_cache(stem)
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as npz_file:
        arrays = {key: np.asarray(npz_file[key]) for key in npz_file.files}
    arrays["node_emb"] = arrays["node_emb"].copy()
    arrays["node_emb"][0, 0] = 1.0
    np.savez(stem.with_suffix(".npz"), **arrays)
    second = validate_bound_cache(stem)
    assert first.identity == second.identity
    assert first.content_identity != second.content_identity


@pytest.mark.parametrize(
    ("field", "invalid"),
    [("gt", 3), ("query_idx", 2), ("anc_idx", 3)],
)
def test_bound_cache_rejects_out_of_range_indices(
    tmp_path: Path,
    field: str,
    invalid: int,
) -> None:
    stem = tmp_path / "bound"
    _write_bound_cache(stem)
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as npz_file:
        arrays = {key: np.asarray(npz_file[key]) for key in npz_file.files}
    arrays[field] = arrays[field].copy()
    arrays[field][0] = invalid
    np.savez(stem.with_suffix(".npz"), **arrays)
    with pytest.raises(ValueError, match=rf"^{field}: expected integer indices"):
        validate_bound_cache(stem)


def test_bound_cache_rejects_noncanonical_array_dtype(tmp_path: Path) -> None:
    stem = tmp_path / "bound"
    _write_bound_cache(stem)
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as npz_file:
        arrays = {key: np.asarray(npz_file[key]) for key in npz_file.files}
    arrays["gt"] = arrays["gt"].astype(np.int32)
    np.savez(stem.with_suffix(".npz"), **arrays)
    with pytest.raises(ValueError, match=r"^arrays\.dtype: expected"):
        validate_bound_cache(stem)


def test_bound_cache_preserves_numpy_value_error_cause(tmp_path: Path) -> None:
    stem = tmp_path / "bound"
    _write_bound_cache(stem)
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as npz_file:
        arrays = {key: np.asarray(npz_file[key]) for key in npz_file.files}
    arrays["gap"] = np.asarray([{"invalid": True}, {"invalid": False}], dtype=object)
    np.savez(stem.with_suffix(".npz"), **arrays)
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        validate_bound_cache(stem)


def test_bound_cache_schema_rejects_zero_gap_rows(tmp_path: Path) -> None:
    stem = tmp_path / "bound"
    _write_bound_cache(stem)
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as npz_file:
        arrays = {key: np.asarray(npz_file[key]) for key in npz_file.files}
    for key in ("anc_idx", "query_idx", "dzoom"):
        arrays[key] = np.asarray([], dtype=np.int64)
    for key in ("gap", "target_score"):
        arrays[key] = np.asarray([], dtype=np.float32)
    np.savez(stem.with_suffix(".npz"), **arrays)
    metadata = json.loads(stem.with_suffix(".json").read_text())
    metadata.update({"node_ids": ["2_0_0", "2_0_1", "2_1_0"], "n_gap_rows": 0})
    stem.with_suffix(".json").write_text(json.dumps(metadata))
    with pytest.raises(
        ValueError,
        match=r"no parent tiles present.*3 tiles without parents",
    ):
        validate_bound_cache(stem)


class _PatchModel:
    def encode_with_patches(
        self,
        batch: torch.Tensor,
        role: str = "query",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value = 50000.0 if role == "gallery" else 60000.0
        pooled = torch.full((len(batch), 2), value)
        patches = torch.full((len(batch), 3, 2), value, dtype=torch.float16)
        return pooled, patches


def _patch_roundtrip_inputs(tmp_path: Path):
    node_ids = ["0_0_0", "0_0_1"]
    images = [Image.new("RGB", (8, 8)) for _ in node_ids]
    queries = [
        ImageQuery(index, node, np.asarray([0, 0, 256, 256]), 1.0, "other") for index, node in enumerate(node_ids)
    ]
    evalset = EvalSet(
        node_ids,
        [0, 1],
        queries,
        images.__getitem__,
        dict(zip(node_ids, range(2))),
        None,
        0,
        0,
        None,
        8,
        "disabled",
        crop_padding=0.0,
        min_pad_px=0,
    )
    bound_stem = tmp_path / "bound"
    np.savez(bound_stem.with_suffix(".npz"), gt=np.arange(2, dtype=np.int64))
    bound = BoundCacheInfo(
        bound_stem,
        "bound",
        "image",
        {"node_emb": (2, 2), "query_emb": (2, 2)},
        {},
        {"node_ids": node_ids, "categories": ["other", "other"]},
    )
    encoder = SimpleNamespace(
        model=_PatchModel(),
        preprocess=lambda image: torch.zeros(3, 2, 2),
        device=torch.device("cpu"),
        name="fixture",
    )
    return evalset, bound, encoder


def test_dotted_patch_cache_stem_round_trips_through_writer_and_loader(
    tmp_path: Path,
) -> None:
    stem = tmp_path / "image.patches"
    evalset, bound, encoder = _patch_roundtrip_inputs(tmp_path)
    build_patch_cache(evalset, encoder, bound, stem, batch_size=2, workers=0)
    expected = tuple(Path(f"{stem}{suffix}") for suffix in (".gallery.npy", ".query.npy", ".patch.json"))
    assert all(path.is_file() for path in expected)
    loaded = load_patch_cache(stem, bound)
    metadata = json.loads(Path(f"{stem}.patch.json").read_text())
    assert set(metadata) == {"schema_version", "modality", "bound_identity", "source"}
    assert loaded.info.gallery_shape == (2, 3, 2)
    assert loaded.info.query_shape == (2, 3, 2)
    expected_tokens = np.full((2, 3, 2), 1 / np.sqrt(2), dtype=np.float16)
    np.testing.assert_array_equal(loaded.gallery, expected_tokens)
    np.testing.assert_array_equal(loaded.query, expected_tokens)


def test_patch_cache_without_a_sidecar_validates(tmp_path: Path) -> None:
    """Patch tensors validate against the bound cache without a sidecar."""
    bound_stem = tmp_path / "bound"
    patch_stem = tmp_path / "bound.patches"
    _write_bound_cache(bound_stem)
    bound = validate_bound_cache(bound_stem)
    np.save(str(patch_stem) + ".gallery.npy", np.tile(np.array([1, 0], np.float16), (3, 4, 1)))
    np.save(str(patch_stem) + ".query.npy", np.tile(np.array([1, 0], np.float16), (2, 4, 1)))
    assert not Path(str(patch_stem) + ".patch.json").exists()
    patches = validate_patch_cache(patch_stem, bound)
    assert patches.gallery_shape == (3, 4, 2)
    with pytest.raises(ValueError, match="source: expected"):
        validate_patch_cache(patch_stem, bound, expected_source="anything")


def test_patch_writer_normalizes_each_token_in_fp32_before_fp16(tmp_path: Path) -> None:
    evalset, bound, encoder = _patch_roundtrip_inputs(tmp_path)
    stem = tmp_path / "patch"
    build_patch_cache(evalset, encoder, bound, stem, batch_size=1, workers=0)
    for role in ("gallery", "query"):
        raw = encoder.model.encode_with_patches(torch.zeros(1, 3, 2, 2), role=role)[1]
        assert torch.linalg.vector_norm(raw, dim=-1).isinf().all()
        written = np.load(Path(f"{stem}.{role}.npy"), mmap_mode="r")
        assert written.dtype == np.float16
        norms = np.linalg.norm(written.astype(np.float32), axis=-1)
        np.testing.assert_allclose(norms, 1.0, rtol=0, atol=1e-3)


@pytest.mark.parametrize("role", ("gallery", "query"))
@pytest.mark.parametrize("value", (2.0, 0.0, np.nan, np.inf))
def test_patch_cache_rejects_nonunit_tokens(tmp_path: Path, role: str, value: float) -> None:
    stem = tmp_path / "patch"
    bound_stem = tmp_path / "bound"
    _write_bound_cache(bound_stem)
    bound = validate_bound_cache(bound_stem)
    for name, count in (("gallery", 3), ("query", 2)):
        tokens = np.tile(np.array([1, 0], np.float16), (count, 4, 1))
        if name == role:
            tokens[-1, -1] = [value, 0]
        np.save(Path(f"{stem}.{name}.npy"), tokens)
    with pytest.raises(ValueError) as error:
        validate_patch_cache(stem, bound)
    assert str(error.value).startswith(f"patch_cache: expected unit-normalized tokens in {stem}.{role}.npy, got")


def test_patch_cache_samples_both_mapped_files_in_bounded_fp32(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stem = tmp_path / "patch"
    shapes = {"node_emb": (4097, 2), "query_emb": (2051, 2)}
    bound = BoundCacheInfo(stem, "bound", "image", shapes, {}, {})
    for role, count in (("gallery", 4097), ("query", 2051)):
        values = np.lib.format.open_memmap(Path(f"{stem}.{role}.npy"), mode="w+", dtype=np.float16, shape=(count, 3, 2))
        values[:] = [1, 0]
        values.flush()
        del values
    norm = np.linalg.norm
    seen = []

    def bounded_norm(values, **kwargs):
        assert values.dtype == np.float32
        assert values.shape == (1024, 2)
        seen.append(values.shape)
        return norm(values, **kwargs)

    monkeypatch.setattr(np.linalg, "norm", bounded_norm)
    validate_patch_cache(stem, bound)
    assert len(seen) == 2

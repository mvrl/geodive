"""Test text-cache construction and deterministic complete-site subsets."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from geodive.bounds.targets import object_ancestor_gaps
from geodive.cache.schema import validate_bound_cache
from geodive.cache.subset import _subset_metadata, build_cache_subset
from geodive.cache.text import _metadata, build_text_cache
from geodive.text_config import TextCacheConfig, TextEncoderOptions, TextSubsetConfig
from geodive.tree import PyramidTree, subtree_members


class TinyTextEncoder:
    """Encode fixture captions into fixed aligned vectors."""

    name = "tiny-text"

    def encode_text(self, texts):
        vectors = {"red": [1, 0, 0], "green": [0, 1, 0], "blue": [0, 0, 1]}
        return torch.as_tensor([vectors[text] for text in texts], dtype=torch.float32)


def _header(output: Path) -> dict:
    return {
        "run_id": "tiny",
        "run_seed": 0,
        "device": "cpu",
        "output": str(output),
    }


def _source_cache(stem: Path) -> tuple[list[str], np.ndarray]:
    nodes = ["1_0_0", "2_0_0", "1_1_0", "2_2_0", "1_0_1", "2_0_2"]
    embeddings = np.asarray([[1, 1, 0], [1, 0, 0], [0, 1, 1], [0, 1, 0], [1, 0, 1], [0, 0, 1]], np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    query = embeddings[[1, 3, 5]]
    targets = [nodes[index] for index in (1, 3, 5)]
    gaps = object_ancestor_gaps(query, targets, embeddings, PyramidTree(nodes))
    arrays = {
        "node_emb": embeddings,
        "query_emb": query,
        "gt": np.asarray([1, 3, 5]),
        "size_fracs": np.full(3, 0.1, np.float32),
        **{key: gaps[key] for key in ("anc_idx", "gap", "query_idx", "target_score", "dzoom")},
    }
    np.savez(stem.with_suffix(".npz"), **arrays)
    metadata = {
        "schema_version": 1,
        "modality": "image",
        "node_ids": nodes,
        "dataset": "tiny",
        "encoder": "tiny-image",
        "categories": ["a", "b", "c"],
        "n_queries": 3,
        "n_gap_rows": len(gaps["gap"]),
        "source": {"revision": "fixture"},
    }
    stem.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    return nodes, embeddings


def _text_config(output: Path, source: Path, captions: Path) -> TextCacheConfig:
    encoder = TextEncoderOptions("open_clip", "tiny", "fixture", "")
    return TextCacheConfig(
        **_header(output),
        mode="text",
        source_cache=str(source),
        captions=str(captions),
        encoder=encoder,
        batch_size=2,
        max_queries=3,
        sampling_seed=42,
        category_column="sample_label",
        query_id_column="inst_local_id",
    )


def test_text_cache_reuses_gallery_and_marks_placeholder_sizes(tmp_path: Path) -> None:
    source, output = tmp_path / "image", tmp_path / "text"
    nodes, embeddings = _source_cache(source)
    captions = tmp_path / "captions.parquet"
    pd.DataFrame(
        {
            "inst_local_id": [11, 12, 13],
            "anchor_tile_id": [nodes[1], nodes[3], nodes[5]],
            "caption": ["red", "green", "blue"],
            "sample_label": ["x", "y", "z"],
        }
    ).to_parquet(captions)
    info = build_text_cache(_text_config(output, source, captions), "error", encoder=TinyTextEncoder())
    assert info.modality == "text" and info.metadata["query_ids"] == ["11", "12", "13"]
    assert info.metadata["size_fracs_are_placeholder"] is True
    with np.load(output.with_suffix(".npz"), allow_pickle=False) as npz_file:
        np.testing.assert_array_equal(npz_file["node_emb"], embeddings)
        np.testing.assert_array_equal(npz_file["size_fracs"], np.ones(3, np.float32))


def test_subset_is_deterministic_and_never_splits_a_site(tmp_path: Path) -> None:
    source, text = tmp_path / "image", tmp_path / "text"
    nodes, _ = _source_cache(source)
    captions = tmp_path / "captions.parquet"
    pd.DataFrame(
        {
            "inst_local_id": [11, 12, 13],
            "anchor_tile_id": [nodes[1], nodes[3], nodes[5]],
            "caption": ["red", "green", "blue"],
            "sample_label": ["x", "y", "z"],
        }
    ).to_parquet(captions)
    build_text_cache(_text_config(text, source, captions), "error", encoder=TinyTextEncoder())
    configs = [
        TextSubsetConfig(**_header(tmp_path / name), mode="subset", source_cache=str(text), n_sites=2, subset_seed=0)
        for name in ("subset_a", "subset_b")
    ]
    first, second = (build_cache_subset(config, "error") for config in configs)
    assert first.identity == second.identity and first.metadata["query_ids"] == second.metadata["query_ids"]
    assert first.metadata["tree"]["n_roots"] == 2
    selected_tree = PyramidTree(first.metadata["node_ids"])
    assert len(selected_tree.natural_roots()) == 2
    source_tree, selected = PyramidTree(nodes), set(first.metadata["node_ids"])
    for root_index in source_tree.index_view().roots:
        site = {nodes[int(index)] for index in subtree_members(source_tree)[int(root_index)]}
        assert site <= selected or site.isdisjoint(selected)


def test_text_cache_resume_refuses_changed_inputs_and_selection(tmp_path: Path) -> None:
    source, output = tmp_path / "image", tmp_path / "text"
    nodes, _ = _source_cache(source)
    captions = tmp_path / "captions.parquet"
    frame = pd.DataFrame(
        {
            "inst_local_id": [11, 12, 13],
            "anchor_tile_id": [nodes[1], nodes[3], nodes[5]],
            "caption": ["red", "green", "blue"],
            "sample_label": ["x", "y", "z"],
        }
    )
    frame.to_parquet(captions)
    config = _text_config(output, source, captions)
    build_text_cache(config, "error", encoder=TinyTextEncoder())
    build_text_cache(config, "resume", encoder=TinyTextEncoder())
    with pytest.raises(ValueError, match="source"):
        build_text_cache(
            replace(config, max_queries=2),
            "resume",
            encoder=TinyTextEncoder(),
        )
    frame.assign(caption=["green", "green", "blue"]).to_parquet(captions)
    with pytest.raises(ValueError, match="source"):
        build_text_cache(config, "resume", encoder=TinyTextEncoder())


def test_text_cache_requires_configured_identity_columns(tmp_path: Path) -> None:
    source, output = tmp_path / "image", tmp_path / "text"
    nodes, _ = _source_cache(source)
    captions = tmp_path / "captions.parquet"
    pd.DataFrame(
        {
            "inst_local_id": [11],
            "anchor_tile_id": [nodes[1]],
            "caption": ["red"],
            "sample_label": ["x"],
        }
    ).to_parquet(captions)
    config = replace(_text_config(output, source, captions), category_column="typo")
    with pytest.raises(ValueError, match="expected frame column 'typo'"):
        build_text_cache(config, "error", encoder=TinyTextEncoder())


def test_subset_resume_refuses_changed_source_or_selection(tmp_path: Path) -> None:
    source, text, output = tmp_path / "image", tmp_path / "text", tmp_path / "subset"
    nodes, _ = _source_cache(source)
    captions = tmp_path / "captions.parquet"
    pd.DataFrame(
        {
            "inst_local_id": [11, 12, 13],
            "anchor_tile_id": [nodes[1], nodes[3], nodes[5]],
            "caption": ["red", "green", "blue"],
            "sample_label": ["x", "y", "z"],
        }
    ).to_parquet(captions)
    build_text_cache(_text_config(text, source, captions), "error", encoder=TinyTextEncoder())
    config = TextSubsetConfig(
        **_header(output),
        mode="subset",
        source_cache=str(text),
        n_sites=2,
        subset_seed=0,
    )
    build_cache_subset(config, "error")
    build_cache_subset(config, "resume")
    with pytest.raises(ValueError, match="subset"):
        build_cache_subset(replace(config, n_sites=1), "resume")
    with np.load(text.with_suffix(".npz"), allow_pickle=False) as npz_file:
        arrays = {key: np.asarray(npz_file[key]) for key in npz_file.files}
    arrays["node_emb"] = arrays["node_emb"].copy()
    arrays["node_emb"][0, 0] += 0.25
    np.savez(text.with_suffix(".npz"), **arrays)
    with pytest.raises(ValueError, match="subset"):
        build_cache_subset(config, "resume")


def test_subset_rejects_misaligned_optional_query_metadata(tmp_path: Path) -> None:
    source = tmp_path / "image"
    _source_cache(source)
    info = validate_bound_cache(source)
    metadata = dict(info.metadata)
    metadata["source_query_indices"] = [0]
    broken = replace(info, metadata=metadata)
    config = TextSubsetConfig(
        **_header(tmp_path / "subset"),
        mode="subset",
        source_cache=str(source),
        n_sites=1,
        subset_seed=0,
    )
    with pytest.raises(ValueError, match="metadata.source_query_indices: expected 3 values, got 1"):
        _subset_metadata(
            broken,
            {"gap": np.zeros(1)},
            np.asarray([0]),
            np.asarray([0]),
            config,
            total_sites=3,
        )


def test_text_metadata_requires_source_dataset_name(tmp_path: Path) -> None:
    source = tmp_path / "image"
    _source_cache(source)
    info = validate_bound_cache(source)
    metadata = dict(info.metadata)
    metadata.pop("dataset")
    broken = replace(info, metadata=metadata)
    frame = pd.DataFrame(
        {
            "inst_local_id": [11],
            "sample_label": ["x"],
            "source_query_index": [0],
        }
    )
    config = _text_config(tmp_path / "text", source, tmp_path / "captions")
    with pytest.raises(ValueError, match="source.dataset: expected non-empty string"):
        _metadata(
            config,
            broken,
            frame,
            SimpleNamespace(name="text"),
            {"gap": np.zeros(1)},
        )

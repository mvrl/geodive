"""Test text-cache construction and deterministic complete-site subsets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from geodive.bounds.targets import object_ancestor_gaps
from geodive.cache.subset import build_cache_subset
from geodive.cache.text import build_text_cache
from geodive.config import PathsConfig, RunConfig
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
        "schema_version": 1, "stage": "cache",
        "run": RunConfig("tiny", 0, "cpu", 0),
        "paths": PathsConfig(output.parent, output.parent, output.parent),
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
        "node_emb": embeddings, "query_emb": query, "gt": np.asarray([1, 3, 5]),
        "size_fracs": np.full(3, 0.1, np.float32),
        **{key: gaps[key] for key in ("anc_idx", "gap", "query_idx", "target_score", "dzoom")},
    }
    np.savez(stem.with_suffix(".npz"), **arrays)
    metadata = {
        "schema_version": 1, "modality": "image", "node_ids": nodes,
        "dataset": "tiny", "encoder": "tiny-image", "categories": ["a", "b", "c"],
        "n_queries": 3, "n_gap_rows": len(gaps["gap"]), "source": {"revision": "fixture"},
    }
    stem.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    return nodes, embeddings


def _text_config(output: Path, source: Path, captions: Path) -> TextCacheConfig:
    encoder = TextEncoderOptions("open_clip", "tiny", "fixture", "")
    return TextCacheConfig(
        **_header(output), preset="text.tiny", mode="text", source_cache=str(source),
        captions=str(captions), encoder=encoder, batch_size=2, max_queries=3,
        sampling_seed=42,
        category_column="sample_label", query_id_column="inst_local_id",
    )


def test_text_cache_reuses_gallery_and_marks_placeholder_sizes(tmp_path: Path) -> None:
    source, output = tmp_path / "image", tmp_path / "text"
    nodes, embeddings = _source_cache(source)
    captions = tmp_path / "captions.parquet"
    pd.DataFrame({
        "inst_local_id": [11, 12, 13], "anchor_tile_id": [nodes[1], nodes[3], nodes[5]],
        "caption": ["red", "green", "blue"], "sample_label": ["x", "y", "z"],
    }).to_parquet(captions)
    info = build_text_cache(_text_config(output, source, captions), "error", encoder=TinyTextEncoder())
    assert info.modality == "text" and info.metadata["query_ids"] == ["11", "12", "13"]
    assert info.metadata["size_fracs_are_placeholder"] is True
    with np.load(output.with_suffix(".npz"), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["node_emb"], embeddings)
        np.testing.assert_array_equal(archive["size_fracs"], np.ones(3, np.float32))


def test_subset_is_deterministic_and_never_splits_a_site(tmp_path: Path) -> None:
    source, text = tmp_path / "image", tmp_path / "text"
    nodes, _ = _source_cache(source)
    captions = tmp_path / "captions.parquet"
    pd.DataFrame({
        "inst_local_id": [11, 12, 13], "anchor_tile_id": [nodes[1], nodes[3], nodes[5]],
        "caption": ["red", "green", "blue"], "sample_label": ["x", "y", "z"],
    }).to_parquet(captions)
    build_text_cache(_text_config(text, source, captions), "error", encoder=TinyTextEncoder())
    configs = [TextSubsetConfig(**_header(tmp_path / name), preset="text.s2", mode="subset", source_cache=str(text), n_sites=2, subset_seed=0)
               for name in ("subset_a", "subset_b")]
    first, second = (build_cache_subset(config, "error") for config in configs)
    assert first.identity == second.identity and first.metadata["query_ids"] == second.metadata["query_ids"]
    assert first.metadata["tree"]["n_roots"] == 2
    selected_tree = PyramidTree(first.metadata["node_ids"])
    assert len(selected_tree.natural_roots()) == 2
    source_tree, selected = PyramidTree(nodes), set(first.metadata["node_ids"])
    for root_index in source_tree.index_view().roots:
        site = {nodes[int(index)] for index in subtree_members(source_tree)[int(root_index)]}
        assert site <= selected or site.isdisjoint(selected)

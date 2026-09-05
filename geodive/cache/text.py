"""Encode caption queries over an existing image-gallery bound cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from geodive.adapter.encoders import ImageEncoder, build_encoder
from geodive.bounds.targets import object_ancestor_gaps
from geodive.cache.schema import BOUND_ARRAYS, BoundCacheInfo, CacheExpectation, validate_bound_cache
from geodive.io import artifact_sibling, atomic_write, check_output_paths, sha256_file
from geodive.text_config import TextCacheConfig
from geodive.tree import tree_from_metadata


def _caption_rows(config: TextCacheConfig, node_ids: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_parquet(config.captions).copy()
    required = {"caption", "anchor_tile_id"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"captions: expected columns {sorted(required)}, got missing {missing}")
    frame["caption"] = frame["caption"].astype(str).str.strip().str.strip('"')
    mask = (frame["caption"].str.lower() != "<unparseable>") & frame["anchor_tile_id"].isin(node_ids)
    frame = frame.loc[mask].copy()
    frame["source_query_index"] = frame.index.astype(np.int64)
    if len(frame) > config.max_queries:
        frame = frame.sample(n=config.max_queries, random_state=config.sampling_seed)
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"captions: expected at least one usable query, got {config.captions}")
    return frame


def _encode_queries(encoder: ImageEncoder, captions: list[str], batch_size: int) -> np.ndarray:
    batches = []
    for start in range(0, len(captions), batch_size):
        encoded = encoder.encode_text(captions[start : start + batch_size])
        if encoded is None:
            raise ValueError(f"encoder: expected text tower, got {encoder.name}")
        batches.append(encoded.detach().float().cpu())
    result = torch.cat(batches).numpy().astype(np.float32, copy=False)
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    return result / np.maximum(norms, 1e-8)


def _column_values(frame: pd.DataFrame, column: str, fallback: Any) -> list[str]:
    if column:
        if column not in frame:
            raise ValueError(f"column: expected frame column {column!r}, got missing")
        return [str(value) for value in frame[column].tolist()]
    return [str(fallback(index)) for index in range(len(frame))]


def _source_identity(
    config: TextCacheConfig,
    source: BoundCacheInfo,
) -> dict[str, Any]:
    return {
        "image_cache_identity": source.content_identity,
        "captions_sha256": sha256_file(config.captions),
        "selection": {
            "max_queries": config.max_queries,
            "sampling_seed": config.sampling_seed,
            "category_column": config.category_column,
            "query_id_column": config.query_id_column,
        },
    }


def _metadata(
    config: TextCacheConfig,
    source: BoundCacheInfo,
    frame: pd.DataFrame,
    encoder: ImageEncoder,
    rows: dict[str, np.ndarray],
) -> dict[str, Any]:
    query_ids = _column_values(frame, config.query_id_column, lambda index: frame.iloc[index]["source_query_index"])
    categories = _column_values(frame, config.category_column, lambda index: "text")
    dataset = source.metadata.get("dataset")
    if not isinstance(dataset, str) or not dataset:
        raise ValueError(f"source.dataset: expected non-empty string, got {dataset!r}")
    metadata = dict(source.metadata)
    metadata.update(
        {
            "schema_version": 1,
            "modality": "text",
            "query_modality": "text",
            "dataset": f"text_{dataset}",
            "encoder": encoder.name,
            "categories": categories,
            "query_ids": query_ids,
            "source_query_indices": [int(value) for value in frame["source_query_index"]],
            "n_queries": len(frame),
            "n_gap_rows": len(rows["gap"]),
            "size_fracs_are_placeholder": True,
            "source": _source_identity(config, source),
        }
    )
    metadata.pop("query_crop", None)
    return metadata


def build_text_cache(
    config: TextCacheConfig,
    mode: str,
    *,
    encoder: ImageEncoder | None = None,
) -> BoundCacheInfo:
    """Build one text-query bound cache while preserving the image gallery."""
    output = Path(config.output)
    paths = artifact_sibling(output, ".npz"), artifact_sibling(output, ".json")
    check_output_paths(paths, mode)
    source = validate_bound_cache(config.source_cache, CacheExpectation(modality="image"))
    node_ids = tuple(str(value) for value in source.metadata["node_ids"])
    frame = _caption_rows(config, node_ids)
    text_encoder = encoder or build_encoder(config.encoder.as_mapping(), device=config.device)
    present = tuple(path.is_file() for path in paths)
    if mode == "resume" and all(present):
        expected = CacheExpectation(
            modality="text",
            encoder=text_encoder.name,
            source=_source_identity(config, source),
        )
        resumed = validate_bound_cache(output, expected)
        expected_query_ids = _column_values(
            frame,
            config.query_id_column,
            lambda index: frame.iloc[index]["source_query_index"],
        )
        expected_categories = _column_values(
            frame,
            config.category_column,
            lambda index: "text",
        )
        if resumed.metadata.get("query_ids") != expected_query_ids:
            raise ValueError("query_ids: expected current caption rows, got mismatch")
        if resumed.metadata.get("categories") != expected_categories:
            raise ValueError("categories: expected current caption rows, got mismatch")
        return resumed
    if mode == "resume" and any(present):
        raise ValueError(f"cache: expected complete pair for resume, got {present}")
    with np.load(artifact_sibling(source.stem, ".npz"), allow_pickle=False) as npz_file:
        node_embeddings = np.asarray(npz_file["node_emb"], dtype=np.float32)
    query_embeddings = _encode_queries(text_encoder, frame["caption"].tolist(), config.batch_size)
    if query_embeddings.shape[1] != node_embeddings.shape[1]:
        raise ValueError(f"query_emb: expected width {node_embeddings.shape[1]}, got {query_embeddings.shape[1]}")
    position = {tile_id: index for index, tile_id in enumerate(node_ids)}
    target_ids = [str(value) for value in frame["anchor_tile_id"]]
    rows = object_ancestor_gaps(query_embeddings, target_ids, node_embeddings, tree_from_metadata(source.metadata))
    arrays = {
        "node_emb": node_embeddings,
        "query_emb": query_embeddings,
        "gt": np.asarray([position[value] for value in target_ids], dtype=np.int64),
        "size_fracs": np.ones(len(frame), dtype=np.float32),
        **{key: rows[key] for key in BOUND_ARRAYS if key in rows},
    }
    atomic_write(artifact_sibling(output, ".npz"), arrays, kind="npz", mode=mode)
    atomic_write(
        artifact_sibling(output, ".json"), _metadata(config, source, frame, text_encoder, rows), kind="json", mode=mode
    )
    return validate_bound_cache(output, CacheExpectation(modality="text"))


__all__ = ["build_text_cache"]

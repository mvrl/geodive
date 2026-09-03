"""Dispatch same-cohort reranking and exhaustive MaxSim evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geodive.cache.schema import validate_bound_cache
from geodive.config import RerankConfig
from geodive.io import artifact_sibling, atomic_write
from geodive.maxsim import load_patch_cache
from geodive.metrics import retrieval_summary_schema
from geodive.protocol import node_root_index
from geodive.records import read_visited_records, write_canonical_records
from geodive.rerank import evaluate_maxsim_universes, evaluate_visited
from geodive.reports.numbers_gate import compare_rerank_references
from geodive.search import cosine_matrices
from geodive.stages import validate_or_raise
from geodive.tree import PyramidTree, tree_from_metadata


def _cache_inputs(config: RerankConfig):
    if config.run.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
    info = validate_bound_cache(config.cache)
    with np.load(info.stem.with_suffix(".npz"), allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in ("node_emb", "query_emb", "gt")}
    tree = tree_from_metadata(info.metadata)
    patches = load_patch_cache(config.patch_cache, info) if config.patch_cache else None
    cosine = cosine_matrices(
        arrays["query_emb"], arrays["node_emb"], device=config.run.device, batch_size=256,
    )
    return info, arrays, tree, patches, cosine


def _visited_result(config: RerankConfig, arrays, tree, patches, cosine, path: str, fixed: bool):
    if not path:
        return None
    source = read_visited_records(path)
    arms = tuple(name for name in config.arms if name in source.arms)
    if not arms:
        raise ValueError(f"arms: expected overlap with visited records, got {config.arms}")
    return evaluate_visited(
        source, cosine, arrays["gt"], patches,
        budget_pcts=config.budget_pcts if fixed else (), n_nodes=len(arrays["node_emb"]),
        n_roots=len(tree.index_view().roots), arms=arms, shortlist=config.shortlist,
        k_values=config.k_values, n_boot=config.n_boot, device=config.run.device,
        candidate_batch=config.candidate_batch,
    )


def _universe_result(config: RerankConfig, arrays, tree, patches, cosine):
    requested = tuple(value for value in config.candidate_universes if value != "visited")
    if not requested:
        return {}, {}
    if patches is None:
        raise ValueError("patch_cache: expected cache for MaxSim universes, got empty")
    roots = node_root_index(tree)
    sites = roots[np.asarray(arrays["gt"], dtype=np.int64)]
    return evaluate_maxsim_universes(
        arrays["query_emb"], arrays["node_emb"], arrays["gt"], sites, patches, requested,
        cosine=cosine, shortlist=config.shortlist, k_values=config.k_values,
        device=config.run.device, query_batch=config.query_batch,
        gallery_batch=config.gallery_batch, candidate_batch=config.candidate_batch,
        n_boot=config.n_boot,
    )


def _summary(config: RerankConfig, info, patches, fixed, adaptive, universes, artifacts) -> dict[str, Any]:
    metrics: dict[str, Any] = {"universes": universes}
    if fixed is not None:
        metrics["fixed"] = fixed.table
    if adaptive is not None:
        metrics["adaptive"] = adaptive.table
    return {
        "schema_version": 1,
        "run_id": config.run.id,
        "method": "rerank",
        "dataset": info.metadata.get("dataset"),
        "config": {
            "preset": config.preset, "candidate_universes": list(config.candidate_universes),
            "shortlist": config.shortlist, "arms": list(config.arms),
            "allow_tf32": config.allow_tf32,
        },
        "metrics": metrics,
        "metric_schema": retrieval_summary_schema(),
        "records": artifacts,
        "artifacts": {
            "patch_count": None if patches is None else patches.patch_count,
            "patch_cache": config.patch_cache,
        },
        "status": "ok",
    }


def _write_outputs(output: Path, mode: str, fixed, adaptive, ranks) -> dict[str, str]:
    paths: dict[str, str] = {}
    if fixed is not None:
        path = artifact_sibling(output, ".records.npz")
        write_canonical_records(path, fixed.records, mode=mode)
        paths["fixed"] = str(path)
    if adaptive is not None:
        path = artifact_sibling(output, ".adaptive.records.npz")
        write_canonical_records(path, adaptive.records, mode=mode)
        paths["adaptive"] = str(path)
    if ranks:
        path = artifact_sibling(output, ".universes.npz")
        atomic_write(path, ranks, kind="npz", mode=mode)
        paths["universes"] = str(path)
    return paths


def execute(config: RerankConfig, mode: str) -> None:
    """Run configured universes and atomically write records plus summary."""
    info, arrays, tree, patches, cosine = _cache_inputs(config)
    fixed = _visited_result(config, arrays, tree, patches, cosine, config.records, True)
    adaptive = _visited_result(
        config, arrays, tree, patches, cosine, config.adaptive_records, False,
    )
    ranks, universes = _universe_result(config, arrays, tree, patches, cosine)
    output = Path(config.output)
    artifacts = _write_outputs(output, mode, fixed, adaptive, ranks)
    summary = _summary(config, info, patches, fixed, adaptive, universes, artifacts)
    if config.reference_root:
        try:
            gate = compare_rerank_references(summary, config.reference_root)
        except ValueError as exc:
            gate = {"status": "fail", "error": str(exc)}
        summary["metrics"]["gate"] = gate
        if summary["metrics"]["gate"]["status"] != "pass":
            summary["status"] = "fail"
    atomic_write(output, summary, kind="json", mode=mode)
    if summary["status"] != "ok":
        raise ValueError("rerank gate: expected all reference cells to match, got differences")


def run(args: argparse.Namespace) -> int:
    """Validate configuration and execute reranking."""
    return validate_or_raise("rerank", args, execute)

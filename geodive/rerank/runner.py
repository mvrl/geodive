"""Run same-cohort reranking and exhaustive MaxSim evaluation."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import torch

from geodive.cache.schema import validate_bound_cache
from geodive.rerank.config import RerankConfig
from geodive.io import artifact_sibling, atomic_write
from geodive.rerank.maxsim import load_patch_cache, prepare_patch_cache
from geodive.metrics import retrieval_summary_schema
from geodive.protocol import node_root_index
from geodive.records import read_visited_records, write_canonical_records
from geodive.rerank import evaluate_maxsim_universes, evaluate_visited
from geodive.descent.search import cosine_matrices
from geodive.tree import PyramidTree, tree_from_metadata


def _cache_inputs(config: RerankConfig):
    if config.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
    info = validate_bound_cache(config.cache)
    with np.load(artifact_sibling(info.stem, ".npz"), allow_pickle=False) as npz_file:
        arrays = {key: np.asarray(npz_file[key]) for key in ("node_emb", "query_emb", "gt")}
    tree = tree_from_metadata(info.metadata)
    patches = load_patch_cache(config.patch_cache, info) if config.patch_cache else None
    cosine = cosine_matrices(
        arrays["query_emb"], arrays["node_emb"], device=config.device, batch_size=256,
    )
    if patches is not None:
        patches = prepare_patch_cache(
            patches, config.device, config.gallery_residency,
        )
    return info, arrays, tree, patches, cosine


def _visited_result(config: RerankConfig, arrays, tree, patches, cosine, path: str, fixed: bool):
    if not path:
        return None
    source = read_visited_records(path)
    missing = sorted(set(config.arms).difference(source.arms))
    if missing:
        raise ValueError(
            f"arms: expected every configured name in {path}, got missing {missing}"
        )
    arms = tuple(config.arms)
    return evaluate_visited(
        source, cosine, arrays["gt"], patches,
        budget_pcts=config.budget_pcts if fixed else (), n_nodes=len(arrays["node_emb"]),
        n_roots=len(tree.index_view().roots), arms=arms, shortlist=config.shortlist,
        k_values=config.k_values, n_boot=config.n_boot, device=config.device,
        visited_batch=config.visited_batch,
        candidate_batch=config.candidate_batch,
        bootstrap_seed=config.bootstrap_seed,
    )


def _universe_result(config: RerankConfig, arrays, tree, patches, cosine):
    requested = config.candidate_universes
    if not requested:
        return {}, {}
    if patches is None:
        raise ValueError("patch_cache: expected cache for MaxSim universes, got empty")
    roots = node_root_index(tree)
    sites = roots[np.asarray(arrays["gt"], dtype=np.int64)]
    return evaluate_maxsim_universes(
        arrays["query_emb"], arrays["node_emb"], arrays["gt"], sites, patches, requested,
        cosine=cosine, shortlist=config.shortlist, k_values=config.k_values,
        device=config.device, query_batch=config.query_batch,
        gallery_batch=config.gallery_batch, candidate_batch=config.candidate_batch,
        n_boot=config.n_boot, bootstrap_seed=config.bootstrap_seed,
    )


def _summary(config: RerankConfig, info, patches, fixed, adaptive, universes, artifacts) -> dict[str, Any]:
    metrics: dict[str, Any] = {"universes": universes}
    if fixed is not None:
        metrics["fixed"] = fixed.table
    if adaptive is not None:
        metrics["adaptive"] = adaptive.table
    return {
        "schema_version": 1,
        "run_id": config.run_id,
        "method": "rerank",
        "dataset": info.metadata.get("dataset"),
        "config": {
            "preset": config.preset, "candidate_universes": list(config.candidate_universes),
            "shortlist": config.shortlist, "arms": list(config.arms),
            "visited_batch": config.visited_batch,
            "gallery_residency": config.gallery_residency,
            "allow_tf32": config.allow_tf32,
        },
        "metrics": metrics,
        "metric_schema": retrieval_summary_schema(),
        "records": artifacts,
        "artifacts": {
            "patch_count": None if patches is None else patches.patch_count,
            "patch_cache": config.patch_cache,
            "gallery_residency": None if patches is None else patches.gallery_residency,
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
        if find_spec("geodive.publication") is None:
            raise ValueError(
                f"reference_root: expected a registered reference checker, got {config.reference_root!r}"
            )
        from geodive.publication.numbers_gate import compare_rerank_references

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

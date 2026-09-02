"""Dispatch maintained comparison presets."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Mapping

from geodive.cache.schema import validate_bound_cache
from geodive.compare_config import ZoomEyeParameters
from geodive.comparisons.zoomeye.client import OpenAIClient, QueryScorer
from geodive.comparisons.zoomeye.images import ImageRepository
from geodive.comparisons.zoomeye.manifest import load_manifest, sha256_json
from geodive.comparisons.zoomeye.preflight import run_preflight
from geodive.comparisons.zoomeye.search import EnginePolicy, arm_name, run_tiles4_search
from geodive.config import CompareConfig
from geodive.io import atomic_write, validate_artifact
from geodive.stages import validate_or_raise
from geodive.tree import PyramidTree


def _jsonl(rows: list[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(dict(row), sort_keys=True, separators=(",", ":")) + "\n" for row in rows)


def _select_queries(rows: list[dict[str, Any]], indices: tuple[int, ...]) -> list[dict[str, Any]]:
    by_index = {int(row["subset_index"]): row for row in rows}
    missing = [index for index in indices if index not in by_index]
    if missing:
        raise ValueError(f"parameters.query_indices: expected manifest members, got missing {missing}")
    return [by_index[index] for index in indices]


async def _run_query(
    row: Mapping[str, Any], tree: PyramidTree, images: ImageRepository,
    client: OpenAIClient, policy: EnginePolicy, caps: Mapping[float, int],
) -> tuple[dict[str, Any], list[dict[str, object]]]:
    started = time.perf_counter()
    base = {
        key: row[key] for key in (
            "subset_index", "parent_pool_index", "inst_id", "site_id", "target_tile",
            "root_tile", "target_depth", "query_image_sha256",
        )
    }
    try:
        query_image = images.query_crop(row)
        scorer = QueryScorer(tree, images, query_image, client)
        caption = await scorer.generate_caption()
        result = await run_tiles4_search(
            tree, scorer, query=int(row["subset_index"]), policy=policy,
            caps=caps, target_tile=str(row["target_tile"]),
        )
        summary = {
            **base, "complete": True, "caption": caption,
            "wall_seconds": time.perf_counter() - started,
            "natural_stop": result.natural_stop, "checkpoints": result.checkpoints,
        }
        return summary, list(result.visits)
    except Exception as exc:
        return {
            **base, "complete": False, "error_type": type(exc).__name__,
            "error": str(exc), "wall_seconds": time.perf_counter() - started,
        }, []


async def _run_zoomeye(
    config: CompareConfig, parameters: ZoomEyeParameters, tree: PyramidTree,
    rows: list[dict[str, Any]], caps: Mapping[float, int], output: Path, mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, object]], dict[str, Any]]:
    images = ImageRepository(parameters.imagery)
    query_limit = asyncio.Semaphore(parameters.query_concurrency)
    policy = EnginePolicy.for_engine(parameters.engine)
    async with OpenAIClient(
        parameters.endpoint, parameters.engine, parameters.api_key,
        concurrency=parameters.request_concurrency, timeout=parameters.timeout_seconds,
    ) as client:
        preflight = await run_preflight(client, images, tree, rows[0])
        atomic_write(output / "preflight.json", preflight, kind="json", mode=mode)

        async def bounded(row: Mapping[str, Any]):
            async with query_limit:
                return await _run_query(row, tree, images, client, policy, caps)

        results = await asyncio.gather(*(bounded(row) for row in rows))
    summaries = sorted((result[0] for result in results), key=lambda row: int(row["subset_index"]))
    visits = sorted(
        (visit for result in results for visit in result[1]),
        key=lambda row: (int(row["query"]), int(row["step"])),
    )
    return summaries, visits, preflight


def _manifest(
    config: CompareConfig, parameters: ZoomEyeParameters, tree: PyramidTree,
    header: Mapping[str, Any], summaries: list[Mapping[str, Any]], output: Path,
) -> dict[str, Any]:
    complete = [row for row in summaries if row["complete"]]
    return {
        "schema_version": 1, "run_id": config.run.id, "seed": config.run.seed,
        "preset": config.preset, "arm": arm_name(parameters.engine), "engine": parameters.engine,
        "model_revision": parameters.model_revision, "variant": "caption_first", "tree_mode": "tiles4",
        "n_nodes": len(tree.nodes), "n_roots": len(tree.natural_roots()),
        "n_queries_requested": len(summaries), "n_queries_complete": len(complete),
        "n_queries_failed": len(summaries) - len(complete),
        "query_indices": list(parameters.query_indices), "budget_pcts": list(parameters.budget_pcts),
        "ordered_gallery_sha256": header["ordered_gallery_sha256"],
        "outputs": {"queries": str(output / "queries.jsonl"), "records": str(output / "records.jsonl")},
    }


def execute(config: CompareConfig, mode: str) -> None:
    """Execute one maintained ZoomEye preset."""
    parameters = config.parameters
    if not isinstance(parameters, ZoomEyeParameters):
        raise NotImplementedError(
            f"parameters: expected available comparison implementation, got {type(parameters).__name__}"
        )
    output = Path(config.output)
    final = output / "run_manifest.json"
    if mode == "resume" and final.exists():
        validate_artifact(final, "json")
        return
    info = validate_bound_cache(parameters.cache)
    tree = PyramidTree(info.metadata["node_ids"])
    header, manifest_rows = load_manifest(parameters.manifest)
    gallery_hash = sha256_json(list(tree.nodes))
    if header["ordered_gallery_sha256"] != gallery_hash:
        raise ValueError(
            f"manifest.ordered_gallery_sha256: expected {gallery_hash}, got {header['ordered_gallery_sha256']}"
        )
    rows = _select_queries(manifest_rows, parameters.query_indices)
    caps = {
        pct: max(len(tree.natural_roots()), int(len(tree.nodes) * pct / 100.0))
        for pct in parameters.budget_pcts
    }
    summaries, visits, _ = asyncio.run(
        _run_zoomeye(config, parameters, tree, rows, caps, output, mode)
    )
    atomic_write(output / "queries.jsonl", _jsonl(summaries), kind="text", mode=mode)
    atomic_write(output / "records.jsonl", _jsonl(visits), kind="text", mode=mode)
    artifact = _manifest(config, parameters, tree, header, summaries, output)
    atomic_write(final, artifact, kind="json", mode=mode)


def run(args: argparse.Namespace) -> int:
    """Validate configuration and execute a maintained comparison."""
    return validate_or_raise("compare", args, execute)

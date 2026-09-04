"""Run the two registered ZoomEye presets through the comparison registry."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from geodive.cache.schema import validate_bound_cache
from geodive.comparisons.config import ZoomEyeParameters
from geodive.comparisons.spec import ComparisonSpec, ComparisonOutput, comparison_output
from geodive.comparisons.zoomeye.client import OpenAIClient, QueryScorer
from geodive.comparisons.zoomeye.images import ImageRepository
from geodive.comparisons.zoomeye.manifest import load_manifest, sha256_json
from geodive.comparisons.zoomeye.preflight import run_preflight
from geodive.comparisons.zoomeye.search import EnginePolicy, arm_name, run_tiles4_search
from geodive.costs import budget_percent_to_cap
from geodive.records import make_canonical_records, empty_rows
from geodive.tree import PyramidTree, tree_from_metadata


@dataclass(frozen=True)
class ZoomEyeRequest:
    """Hold one validated ZoomEye run and its aligned inputs."""

    preset: str
    run_id: str
    seed: int
    parameters: ZoomEyeParameters
    tree: PyramidTree
    header: Mapping[str, Any]
    queries: tuple[Mapping[str, Any], ...]
    caps: Mapping[float, int]
    dataset: str


def _parameters(values: Mapping[str, Any]) -> ZoomEyeParameters:
    converted = dict(values)
    converted["query_indices"] = tuple(int(value) for value in values["query_indices"])
    converted["budget_pcts"] = tuple(float(value) for value in values["budget_pcts"])
    converted["k_values"] = tuple(int(value) for value in values["k_values"])
    return ZoomEyeParameters(**converted)


def _select_queries(
    rows: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
) -> tuple[Mapping[str, Any], ...]:
    by_index: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        index = int(row["subset_index"])
        if index in by_index:
            raise ValueError(f"manifest.subset_index: expected unique values, got duplicate {index}")
        by_index[index] = row
    missing = [int(index) for index in indices if int(index) not in by_index]
    if missing:
        raise ValueError(f"parameters.query_indices: expected manifest members, got missing {missing}")
    return tuple(by_index[int(index)] for index in indices)


def _budget_caps(tree: PyramidTree, budget_pcts: Sequence[float]) -> dict[float, int]:
    n_nodes, n_roots = len(tree.nodes), len(tree.natural_roots())
    return {pct: budget_percent_to_cap(pct, n_nodes, n_roots).realized_cap for pct in budget_pcts}


def prepare(config: Any) -> ZoomEyeRequest:
    """Load and align the bound cache and explicit manifest cohort."""
    parameters = _parameters(config.parameters)
    info = validate_bound_cache(parameters.cache)
    tree = tree_from_metadata(info.metadata)
    header, manifest_rows = load_manifest(parameters.manifest)
    gallery_hash = sha256_json(list(tree.nodes))
    if header["ordered_gallery_sha256"] != gallery_hash:
        raise ValueError(
            f"manifest.ordered_gallery_sha256: expected {gallery_hash}, got {header['ordered_gallery_sha256']}"
        )
    queries = _select_queries(manifest_rows, parameters.query_indices)
    caps = _budget_caps(tree, parameters.budget_pcts)
    return ZoomEyeRequest(
        config.preset,
        config.run_id,
        config.run_seed,
        parameters,
        tree,
        header,
        queries,
        caps,
        str(info.metadata.get("dataset", "")),
    )


async def _run_query(
    row: Mapping[str, Any],
    tree: PyramidTree,
    images: ImageRepository,
    client: OpenAIClient,
    policy: EnginePolicy,
    caps: Mapping[float, int],
) -> tuple[dict[str, Any], list[dict[str, object]]]:
    started = time.perf_counter()
    keys = (
        "subset_index",
        "parent_pool_index",
        "inst_id",
        "site_id",
        "target_tile",
        "root_tile",
        "target_depth",
        "query_image_sha256",
    )
    base = {key: row[key] for key in keys}
    try:
        query_image = images.query_crop(row)
        scorer = QueryScorer(tree, images, query_image, client)
        caption = await scorer.generate_caption()
        result = await run_tiles4_search(
            tree,
            scorer,
            query=int(row["subset_index"]),
            policy=policy,
            caps=caps,
            target_tile=str(row["target_tile"]),
        )
        summary = {
            **base,
            "complete": True,
            "caption": caption,
            "wall_seconds": time.perf_counter() - started,
            "natural_stop": result.natural_stop,
            "checkpoints": result.checkpoints,
        }
        return summary, list(result.visits)
    except Exception as exc:
        return {
            **base,
            "complete": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "wall_seconds": time.perf_counter() - started,
        }, []


async def _run_zoomeye(
    request: ZoomEyeRequest,
) -> tuple[list[dict[str, Any]], list[dict[str, object]], dict[str, Any]]:
    parameters = request.parameters
    images = ImageRepository(parameters.imagery)
    query_limit = asyncio.Semaphore(parameters.query_concurrency)
    policy = EnginePolicy.for_engine(parameters.engine)
    async with OpenAIClient(
        parameters.endpoint,
        parameters.engine,
        parameters.api_key,
        concurrency=parameters.request_concurrency,
        timeout=parameters.timeout_seconds,
    ) as client:
        preflight = await run_preflight(client, images, request.tree, request.queries[0])

        async def bounded(row: Mapping[str, Any]):
            async with query_limit:
                return await _run_query(row, request.tree, images, client, policy, request.caps)

        results = await asyncio.gather(*(bounded(row) for row in request.queries))
    summaries = sorted((result[0] for result in results), key=lambda row: int(row["subset_index"]))
    visits = sorted(
        (visit for result in results for visit in result[1]),
        key=lambda row: (int(row["query"]), int(row["step"])),
    )
    return summaries, visits, preflight


def _canonical_output(
    request: ZoomEyeRequest,
    summaries: Sequence[Mapping[str, Any]],
    visits: Sequence[Mapping[str, object]],
):
    rows, prefixes = empty_rows(), []
    node_index = {tile: index for index, tile in enumerate(request.tree.nodes)}
    site_index = {site: index for index, site in enumerate(sorted({str(row["site_id"]) for row in summaries}))}
    visits_by_query: dict[int, list[Mapping[str, object]]] = {}
    for visit in visits:
        visits_by_query.setdefault(int(visit["query"]), []).append(visit)
    for summary in summaries:
        if not summary["complete"]:
            continue
        query = int(summary["subset_index"])
        ordered = visits_by_query[query]
        for pct in request.parameters.budget_pcts:
            checkpoint = summary["checkpoints"][str(float(pct))]
            realized = int(checkpoint["unique_tiles_visited"])
            prefix = [node_index[str(row["tile"])] for row in ordered[:realized]]
            rank = checkpoint["native_rank"]
            values = {
                "seed": request.seed,
                "fold": -1,
                "query": query,
                "site": site_index[str(summary["site_id"])],
                "arm": 0,
                "budget_pct": pct,
                "requested_cap": request.caps[pct],
                "realized_cap": realized,
                "reached": bool(checkpoint["target_reached"]),
                "rank": realized + 1 if rank is None else int(rank),
            }
            for key, value in values.items():
                rows[key].append(value)
            prefixes.append(prefix)
    return make_canonical_records((arm_name(request.parameters.engine),), rows, prefixes)


def _manifest(
    request: ZoomEyeRequest,
    summaries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    complete = sum(bool(row["complete"]) for row in summaries)
    return {
        "schema_version": 1,
        "run_id": request.run_id,
        "seed": request.seed,
        "preset": request.preset,
        "arm": arm_name(request.parameters.engine),
        "engine": request.parameters.engine,
        "model_revision": request.parameters.model_revision,
        "model_revision_source": "configured_request_not_endpoint_observation",
        "variant": "caption_first",
        "tree_mode": "tiles4",
        "n_nodes": len(request.tree.nodes),
        "n_roots": len(request.tree.natural_roots()),
        "n_queries_requested": len(summaries),
        "n_queries_complete": complete,
        "n_queries_failed": len(summaries) - complete,
        "query_indices": list(request.parameters.query_indices),
        "budget_pcts": list(request.parameters.budget_pcts),
        "ordered_gallery_sha256": request.header["ordered_gallery_sha256"],
    }


def _trace_artifact(visits: Sequence[Mapping[str, object]]) -> dict[str, np.ndarray]:
    return {
        "query": np.asarray([row["query"] for row in visits], dtype=np.int32),
        "step": np.asarray([row["step"] for row in visits], dtype=np.int32),
        "tile": np.asarray([row["tile"] for row in visits], dtype=np.str_),
        "existence": np.asarray([row["existence"] for row in visits], dtype=np.float32),
    }


def _query_artifact(summaries: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    encoded = [json.dumps(dict(row), sort_keys=True, separators=(",", ":")) for row in summaries]
    return {"json": np.asarray(encoded, dtype=np.str_)}


def evaluate(request: ZoomEyeRequest) -> ComparisonOutput:
    """Run one endpoint-backed ZoomEye comparison and return shared artifacts."""
    summaries, visits, preflight = asyncio.run(_run_zoomeye(request))
    records = _canonical_output(request, summaries, visits)
    manifest = _manifest(request, summaries)
    result = comparison_output(
        records,
        preset=request.preset,
        dataset=request.dataset,
        k_values=request.parameters.k_values,
        details={"run_manifest": manifest, "preflight": preflight},
        artifacts={
            "queries": ("npz", _query_artifact(summaries)),
            "trace": ("npz", _trace_artifact(visits)),
        },
    )
    status = "ok" if manifest["n_queries_failed"] == 0 else "partial"
    return ComparisonOutput(records, {**result.summary, "status": status}, result.artifacts)


PRESETS = (
    ComparisonSpec("zoomeye.llava_caption_first_tiles4", "manifest", "tile_forwards", prepare, evaluate),
    ComparisonSpec("zoomeye.qwen3_caption_first_tiles4", "manifest", "tile_forwards", prepare, evaluate),
)


__all__ = ["PRESETS", "ZoomEyeRequest", "evaluate", "prepare"]

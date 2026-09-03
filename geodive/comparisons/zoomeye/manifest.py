"""Build and validate deterministic site-stratified ZoomEye manifests."""

from __future__ import annotations

import bisect
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from geodive.cache.schema import validate_bound_cache
from geodive.comparisons.zoomeye.images import ImageRepository, root_of
from geodive.io import artifact_sibling, atomic_write
from geodive.tree import PyramidTree

SELECTION_SEED = 20260817
PARENT_POOL_SEED = 42
PARENT_POOL_SIZE = 5000
SUBSET_SIZE = 500
SMOKE_SIZE = 10
MANIFEST_VERSION = "zoomeye_stitch_500_v1"
STRAT_FIELDS = ("target_depth", "area_quartile", "category_bucket")


def canonical_json(value: Any) -> str:
    """Serialize one value for stable artifact hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_json(value: Any) -> str:
    """Hash a canonical JSON value."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"jsonl.line: expected JSON at {line_number}, got invalid") from exc
            if not isinstance(row, dict):
                raise ValueError(f"jsonl.line: expected mapping at {line_number}, got {type(row).__name__}")
            rows.append(row)
    return rows


def load_manifest(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a manifest and verify its ordered query digest."""
    records = _jsonl(path)
    if not records or records[0].get("record_type") != "manifest_header":
        raise ValueError("manifest.header: expected first header record, got missing")
    header, queries = records[0], records[1:]
    if any(row.get("record_type") != "query" for row in queries):
        raise ValueError("manifest.records: expected query records, got other record type")
    hashed = [{key: value for key, value in row.items() if key != "record_type"} for row in queries]
    expected, actual = header.get("ordered_queries_sha256"), sha256_json(hashed)
    if expected != actual:
        raise ValueError(f"manifest.ordered_queries_sha256: expected {expected}, got {actual}")
    if int(header.get("subset_size", -1)) != len(queries):
        raise ValueError(f"manifest.subset_size: expected {len(queries)}, got {header.get('subset_size')}")
    return header, queries


def assign_area_quartiles(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Assign deterministic within-depth linear area quartiles."""
    by_depth: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_depth[int(row["target_depth"])].append(index)
    cutpoints: dict[str, list[float]] = {}
    for depth in sorted(by_depth):
        indices = by_depth[depth]
        values = np.asarray([float(rows[index]["size_frac"]) for index in indices])
        cuts = [float(value) for value in np.quantile(values, [0.25, 0.50, 0.75], method="linear")]
        cutpoints[str(depth)] = cuts
        for index in indices:
            rows[index]["area_quartile"] = bisect.bisect_right(cuts, float(rows[index]["size_frac"])) + 1
    return cutpoints


def fold_rare_categories(rows: list[dict[str, Any]], minimum: int = 5) -> dict[str, int]:
    """Fold categories with fewer than the requested parent-pool count."""
    counts = Counter(str(row["category"]) for row in rows)
    for row in rows:
        category = str(row["category"])
        row["category_bucket"] = category if counts[category] >= minimum else "other_rare"
    return dict(sorted(counts.items()))


def _targets(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[Any, float]]:
    total = float(len(rows))
    return {
        field: {key: count / total for key, count in Counter(row[field] for row in rows).items()}
        for field in STRAT_FIELDS
    }


def _deviation(
    counts: Mapping[str, Counter], targets: Mapping[str, Mapping[Any, float]],
    candidate: Mapping[str, Any], next_size: int,
) -> float:
    return sum(
        abs((counts[field][value] + int(value == candidate[field])) / next_size - proportion)
        for field in STRAT_FIELDS for value, proportion in targets[field].items()
    )


def select_stratified(
    rows: Sequence[Mapping[str, Any]], *, size: int = SUBSET_SIZE, seed: int = SELECTION_SEED,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Select one per site, then two per site, before relaxing only that cap."""
    if size <= 0 or size > len(rows):
        raise ValueError(f"size: expected value in [1, {len(rows)}], got {size}")
    targets, selected, selected_set = _targets(rows), [], set()
    site_counts: Counter = Counter()
    counts = {field: Counter() for field in STRAT_FIELDS}
    ties = [hashlib.sha256(f"{seed}|{row['inst_id']}".encode()).hexdigest() for row in rows]

    def choose(eligible: Iterable[int]) -> int:
        return min(eligible, key=lambda index: (_deviation(counts, targets, rows[index], len(selected) + 1), ties[index]))

    def add(index: int) -> None:
        selected.append(index)
        selected_set.add(index)
        site_counts[str(rows[index]["site_id"])] += 1
        for field in STRAT_FIELDS:
            counts[field][rows[index][field]] += 1

    sites = {str(row["site_id"]) for row in rows}
    while len(site_counts) < len(sites) and len(selected) < size:
        eligible = [i for i, row in enumerate(rows) if i not in selected_set and not site_counts[str(row["site_id"])]]
        if not eligible:
            break
        add(choose(eligible))
    while len(selected) < size:
        eligible = [i for i, row in enumerate(rows) if i not in selected_set and site_counts[str(row["site_id"])] < 2]
        if not eligible:
            break
        add(choose(eligible))
    exceptions = [] if len(selected) == size else [{
        "kind": "per_site_cap_relaxed", "selected_before_relaxation": len(selected), "requested": size,
    }]
    while len(selected) < size:
        add(choose(i for i in range(len(rows)) if i not in selected_set))
    return selected, exceptions


def prepare_parent_rows(
    metadata_path: str | Path, cache_stem: str | Path, imagery: ImageRepository | None = None,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Align query metadata to the bound cache and derive selection fields."""
    info = validate_bound_cache(cache_stem)
    rows = _jsonl(metadata_path)
    with np.load(artifact_sibling(info.stem, ".npz"), allow_pickle=False) as archive:
        gt = np.asarray(archive["gt"], dtype=np.int64)
        size_fracs = np.asarray(archive["size_fracs"], dtype=np.float64)
    node_ids = list(map(str, info.metadata["node_ids"]))
    categories = list(map(str, info.metadata.get("categories", [])))
    if len(rows) != len(gt) or sorted(int(row["parent_pool_index"]) for row in rows) != list(range(len(gt))):
        raise ValueError(f"query_metadata: expected {len(gt)} aligned rows, got {len(rows)}")
    tree = PyramidTree(node_ids)
    rows.sort(key=lambda row: int(row["parent_pool_index"]))
    for index, row in enumerate(rows):
        target = node_ids[int(gt[index])]
        if str(row["target_tile"]) != target:
            raise ValueError(f"query_metadata.target_tile: expected {target}, got {row['target_tile']}")
        row.update({
            "size_frac": float(size_fracs[index]), "target_depth": tree.depth(target),
            "target_zoom": int(target.split("_", 1)[0]), "root_tile": root_of(tree, target),
            "pixel_area": int(round(float(size_fracs[index]) * 256 * 256)),
            "category": categories[index] if categories else str(row["category"]),
        })
        if imagery is not None and "query_image_sha256" not in row:
            crop = imagery.query_crop(row)
            row["query_image_sha256"], row["query_image_size"] = crop.sha256, [crop.width, crop.height]
    cuts = assign_area_quartiles(rows)
    counts = fold_rare_categories(rows)
    return rows, node_ids, {"area_quartile_cutpoints": cuts, "category_counts": counts}


def _distribution(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, dict[str, float | int]]:
    counts, total = Counter(str(row[field]) for row in rows), len(rows)
    return {
        value: {"count": count, "proportion": count / total}
        for value, count in sorted(counts.items())
    }


def _audit(parent: Sequence[Mapping[str, Any]], subset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fields = ("site_id", "target_depth", "area_quartile", "category_bucket", "target_zoom")
    return {field: {"parent_pool": _distribution(parent, field), "subset": _distribution(subset, field)} for field in fields}


def _validate_parent_rows(rows: Sequence[Mapping[str, Any]], size: int) -> None:
    required = {
        "parent_pool_index", "inst_id", "target_tile", "site_id", "root_tile", "target_depth",
        "target_zoom", "size_frac", "pixel_area", "category", "category_bucket", "area_quartile",
        "bbox", "query_image_sha256", "query_image_size",
    }
    for index, row in enumerate(rows):
        missing = sorted(required.difference(row))
        if missing:
            raise ValueError(f"parent_rows[{index}]: expected keys {missing}, got missing")
    if len(rows) - size < SMOKE_SIZE:
        raise ValueError(f"parent_rows: expected {SMOKE_SIZE} unselected smoke rows, got {len(rows) - size}")


def write_manifest(
    output: str | Path, parent_rows: list[dict[str, Any]], node_ids: Sequence[str], *,
    size: int = SUBSET_SIZE, seed: int = SELECTION_SEED, mode: str = "error",
    selection_details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Select and atomically write one complete manifest."""
    _validate_parent_rows(parent_rows, size)
    selected, exceptions = select_stratified(parent_rows, size=size, seed=seed)
    queries = [{**parent_rows[index], "subset_index": subset} for subset, index in enumerate(selected)]
    selected_set = set(selected)
    excluded = [index for index in range(len(parent_rows)) if index not in selected_set]
    excluded.sort(key=lambda index: hashlib.sha256(f"{seed}|smoke|{parent_rows[index]['inst_id']}".encode()).hexdigest())
    smoke = [{**parent_rows[index], "smoke_index": position} for position, index in enumerate(excluded[:SMOKE_SIZE])]
    header = {
        "record_type": "manifest_header", "version": MANIFEST_VERSION, "selection_seed": seed,
        "parent_pool_seed": PARENT_POOL_SEED, "parent_pool_size": len(parent_rows), "subset_size": len(queries),
        "ordered_queries_sha256": sha256_json(queries), "smoke_size": len(smoke),
        "smoke_queries_sha256": sha256_json(smoke), "smoke_queries": smoke,
        "ordered_gallery_sha256": sha256_json(list(node_ids)),
        "stratification": {
            **dict(selection_details or {}), "exceptions": exceptions,
            "audit": _audit(parent_rows, queries),
        },
    }
    payload = "\n".join([canonical_json(header), *(canonical_json({"record_type": "query", **row}) for row in queries)]) + "\n"
    atomic_write(output, payload, kind="text", mode=mode)
    return header


__all__ = [
    "MANIFEST_VERSION", "PARENT_POOL_SEED", "SELECTION_SEED", "SMOKE_SIZE", "SUBSET_SIZE",
    "assign_area_quartiles", "canonical_json", "fold_rare_categories", "load_manifest",
    "prepare_parent_rows", "select_stratified", "sha256_json", "write_manifest",
]

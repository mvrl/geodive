"""Build a ZoomEye query manifest from an aligned image cache and evaluation set."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from geodive.adapter.config import CropOptions
from geodive.cache.config import BatchOptions, CacheConfig
from geodive.cache.runner import _evalset
from geodive.comparisons.spec import ComparisonOutput, ComparisonSpec
from geodive.comparisons.zoomeye.images import encode_image, root_of
from geodive.comparisons.zoomeye.manifest import canonical_json, sha256_json
from geodive.comparisons.zoomeye.selection import (
    assign_area_quartiles,
    distribution_audit,
    fold_rare_categories,
    select_stratified,
)
from geodive.data.gallery import EvalSet
from geodive.descent import DescentData, load_descent_data
from geodive.records import empty_rows, make_canonical_records


def _rebuild_evalset(data: DescentData) -> EvalSet:
    metadata = data.metadata
    for field in ("dataset", "evalset_sampling", "query_crop", "tile_px", "categories_source"):
        if field not in metadata:
            raise ValueError(f"parameters.cache.{field}: expected evaluation metadata, got missing")
    sampling, crop = metadata["evalset_sampling"], metadata["query_crop"]
    for group, values, fields in (
        ("evalset_sampling", sampling, ("num_queries", "seed", "min_pixel_area", "gallery_size")),
        ("query_crop", crop, ("crop_padding", "min_pad_px", "crop_fill_value")),
    ):
        for field in fields:
            if field not in values:
                raise ValueError(f"parameters.cache.{group}.{field}: expected evaluation setting, got missing")
    config = CacheConfig(
        run_id="zoomeye-manifest",
        run_seed=0,
        output="",
        device="cpu",
        mode="image",
        encoder="",
        dataset=metadata.get("dataset_builder", metadata["dataset"]),
        dataset_options=metadata.get("dataset_options", {}),
        num_queries=sampling["num_queries"],
        seed=sampling["seed"],
        min_pixel_area=sampling["min_pixel_area"],
        gallery_size=sampling["gallery_size"],
        tile_px=metadata["tile_px"],
        tag_vocab=None if metadata["categories_source"] == "disabled" else metadata["categories_source"],
        crop=CropOptions(crop["crop_padding"], crop["min_pad_px"]),
        batch=BatchOptions(1, 0),
        source_cache="",
    )
    evalset = _evalset(config)
    evalset.crop_padding = crop["crop_padding"]
    evalset.min_pad_px = crop["min_pad_px"]
    evalset.crop_fill_value = crop["crop_fill_value"]
    return evalset


def build_parent_rows(data: DescentData, evalset: EvalSet) -> list[dict[str, Any]]:
    """Validate evaluation order and derive the parent-pool stratification fields."""
    expected = sha256_json(list(data.tree.nodes))
    actual = sha256_json(list(evalset.gallery_ids))
    if expected != actual:
        raise ValueError(f"parameters.cache.ordered_gallery_sha256: expected {expected}, got {actual}")
    if not np.array_equal(data.arrays["gt"], evalset.ground_truth()):
        raise ValueError("parameters.cache.gt: expected evaluation target order, got mismatch")
    if not np.allclose(data.arrays["size_fracs"], evalset.size_fracs, rtol=0, atol=1e-7):
        raise ValueError("parameters.cache.size_fracs: expected evaluation areas, got mismatch")
    for field, values in (("query_ids", evalset.query_ids), ("categories", evalset.categories)):
        if field in data.metadata and list(data.metadata[field]) != values:
            raise ValueError(f"parameters.cache.{field}: expected evaluation query order, got mismatch")
    rows = []
    for index, query in enumerate(evalset.queries):
        target = query.target_id
        if target not in evalset.site_ids:
            raise ValueError(f"parameters.cache.site_id: expected imagery site for {target}, got missing")
        rows.append(
            {
                "parent_pool_index": index,
                "inst_id": int(query.query_id),
                "target_tile": target,
                "site_id": str(evalset.site_ids[target]),
                "root_tile": root_of(data.tree, target),
                "target_depth": int(data.tree.depth(target)),
                "target_zoom": int(target.split("_", 1)[0]),
                "size_frac": float(query.size_frac),
                "pixel_area": int(round(query.size_frac * evalset.tile_px * evalset.tile_px)),
                "category": query.category,
                "bbox": [float(value) for value in query.bbox_px],
            }
        )
    return rows


def prepare(config: Any) -> tuple[Any, DescentData, EvalSet]:
    """Load the cache and rebuild its evaluation sample without an encoder."""
    data = load_descent_data(config.parameters["cache"])
    if data.metadata.get("modality", "image") != "image":
        raise ValueError(f"parameters.cache.modality: expected image, got {data.metadata['modality']}")
    return config, data, _rebuild_evalset(data)


def evaluate(request: tuple[Any, DescentData, EvalSet]) -> ComparisonOutput:
    """Select and hash query crops and return the manifest with its audit summary."""
    config, data, evalset = request
    parent = build_parent_rows(data, evalset)
    cutpoints = assign_area_quartiles(parent)
    categories = fold_rare_categories(parent)
    seed = config.parameters["selection_seed"]
    selected, exceptions = select_stratified(parent, size=config.parameters["subset_size"], seed=seed)
    queries = []
    for subset_index, index in enumerate(selected):
        image = encode_image(evalset.crop(evalset.queries[index]))
        queries.append(
            {
                **parent[index],
                "subset_index": subset_index,
                "query_image_sha256": image.sha256,
                "query_image_size": [image.width, image.height],
            }
        )
    header = {
        "record_type": "manifest_header",
        "selection_seed": seed,
        "subset_size": len(queries),
        "ordered_queries_sha256": sha256_json(queries),
        "ordered_gallery_sha256": sha256_json(list(data.tree.nodes)),
    }
    records = [header, *({"record_type": "query", **row} for row in queries)]
    payload = "".join(canonical_json(row) + "\n" for row in records)
    summary = {
        "schema_version": 1,
        "method": "compare",
        "preset": config.preset,
        "dataset": data.metadata["dataset"],
        "status": "ok",
        **{key: value for key, value in header.items() if key != "record_type"},
        "file_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "stratification": {
            "area_quartile_cutpoints": cutpoints,
            "category_counts": categories,
            "audit": distribution_audit(parent, queries),
            "exceptions": exceptions,
        },
    }
    return ComparisonOutput(make_canonical_records((), empty_rows()), summary, {"manifest": ("text", payload)})


PRESETS = (ComparisonSpec("zoomeye.manifest", "selection_seed", "query_crops", prepare, evaluate),)

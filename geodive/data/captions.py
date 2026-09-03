"""Generate, merge, and render caption-query artifacts."""

from __future__ import annotations

import io
import json
import textwrap
from glob import glob
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image

from geodive.data.caption_prompt import caption_prompt
from geodive.io import ArtifactInfo, atomic_write
from geodive.text_config import CaptionDataConfig, CaptionExampleConfig, CaptionMergeConfig

SMOD_CODES = (30, 23, 22, 21, 13, 12, 11)
SMOD_NAMES = {
    30: "urban centre", 23: "dense urban", 22: "semi-dense urban", 21: "suburban",
    13: "rural cluster", 12: "low-density rural", 11: "very-low-density rural",
}
WC_CODES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)
WC_NAMES = {
    10: "tree cover", 20: "shrubland", 30: "grassland", 40: "cropland",
    50: "built-up", 60: "bare ground", 70: "snow/ice", 80: "water",
    90: "wetland", 95: "mangrove", 100: "moss/lichen",
}
TIER1_KEYS = {
    "building", "amenity", "shop", "office", "tourism", "leisure", "landuse",
    "natural", "waterway", "highway", "railway", "boundary", "place", "power",
    "sport", "military", "healthcare", "public_transport", "aeroway", "man_made",
    "historic", "religion", "barrier",
}
TIER2_KEYS = {
    "cuisine", "denomination", "residential", "school:type", "building:use", "parking",
    "social_facility", "healthcare:speciality", "service", "tourism:type", "shop:type",
    "industrial", "craft", "roof:shape", "roof:material", "building:material",
}
PRIVATE_KEYS = {
    "name", "alt_name", "short_name", "loc_name", "old_name", "official_name", "ref",
    "operator", "brand", "brand:wikidata", "brand:wikipedia", "wikipedia", "wikidata",
    "phone", "email", "website", "url", "fax", "fid", "source", "import_uuid", "ele",
    "opening_hours", "capacity", "building:levels", "height", "roof:height",
}
PRIVATE_PREFIXES = (
    "addr:", "name:", "tiger:", "gnis:", "nhd:", "contact:", "source:", "ref:",
    "is_in:", "operator:",
)


def keep_tag_pair(key: str, value: str) -> bool:
    """Return whether one metadata pair is safe retrieval context."""
    del value
    if key in PRIVATE_KEYS or any(key.startswith(prefix) for prefix in PRIVATE_PREFIXES):
        return False
    return key in TIER1_KEYS or key in TIER2_KEYS


def summarize_tags(tag_ids: np.ndarray, vocabulary: Mapping[int, tuple[str, str]]) -> str:
    """Summarize at most four safe class tags in stable priority order."""
    primary, secondary, seen = [], [], set()
    for tag_id in np.asarray(tag_ids).tolist():
        if tag_id not in vocabulary:
            continue
        key, value = vocabulary[tag_id]
        if key in seen or not keep_tag_pair(key, value):
            continue
        seen.add(key)
        (primary if key in TIER1_KEYS else secondary).append(f"{key}={value}")
    result = (primary + secondary)[:4]
    return ", ".join(result) if result else "(no class tags)"


def settlement_label(histogram: np.ndarray | None) -> str:
    """Return the dominant settlement class for one histogram."""
    if histogram is None or np.asarray(histogram).sum() == 0:
        return "no data"
    return SMOD_NAMES.get(SMOD_CODES[int(np.argmax(histogram))], "no data")


def landcover_summary(histogram: np.ndarray | None) -> str:
    """Return the three largest land-cover shares above two percent."""
    if histogram is None or np.asarray(histogram).sum() == 0:
        return "no data"
    pairs = [(WC_NAMES[code], float(histogram[i])) for i, code in enumerate(WC_CODES) if histogram[i] > 0.02]
    pairs.sort(key=lambda pair: -pair[1])
    return ", ".join(f"{round(share * 100):d}% {name}" for name, share in pairs[:3])


def caption_crop(
    image: np.ndarray,
    bbox_px: Sequence[float],
    padding_fraction: float = 0.30,
    min_padding_pixels: int = 16,
    tile_pixels: int = 256,
) -> np.ndarray | None:
    """Return the clipped rectangular crop shown to the caption model."""
    array = np.asarray(image)
    height, width = array.shape[:2]
    scale_x, scale_y = width / tile_pixels, height / tile_pixels
    xmin, ymin, xmax, ymax = map(float, bbox_px)
    xmin, xmax = xmin * scale_x, xmax * scale_x
    ymin, ymax = ymin * scale_y, ymax * scale_y
    padding = max(min_padding_pixels, padding_fraction * max(xmax - xmin, ymax - ymin))
    left, top = max(0, int(xmin - padding)), max(0, int(ymin - padding))
    right, bottom = min(width, int(xmax + padding)), min(height, int(ymax + padding))
    return None if right <= left or bottom <= top else array[top:bottom, left:right]


def _load_inputs(config: CaptionDataConfig) -> tuple[list[tuple[int, str]], dict[str, np.ndarray], Any, Any, Any]:
    from datasets import load_from_disk

    manifest = json.loads(Path(config.sample_manifest).read_text(encoding="utf-8"))
    ids, labels = manifest["inst_ids"], manifest.get("labels")
    if not isinstance(labels, list) or len(labels) != len(ids):
        raise ValueError(
            f"sample_manifest.labels: expected {len(ids)} values, got "
            f"{None if labels is None else len(labels)}"
        )
    rows = [(int(value), str(labels[i])) for i, value in enumerate(ids)]
    rows = rows[config.shard.index :: config.shard.count]
    packed = dict(np.load(config.instance_metadata, mmap_mode="r", allow_pickle=False))
    context = dict(np.load(config.context, mmap_mode="r", allow_pickle=False))
    tiles = pd.read_parquet(config.tiles)
    tile_rows = dict(zip(tiles["tile_id"], tiles["hf_indices"], strict=True))
    dataset = load_from_disk(config.dataset)
    dataset = dataset["train"] if hasattr(dataset, "keys") and "train" in dataset else dataset
    vocabulary = torch.load(config.tag_vocab, map_location="cpu", weights_only=False)
    inverse = {index: pair for pair, index in vocabulary.items()}
    return rows, packed, context, tile_rows, (dataset, inverse)


def _exclusive_key(
    values: Mapping[str, Any], candidates: tuple[str, str], field: str,
) -> str:
    present = [key for key in candidates if key in values]
    if len(present) != 1:
        raise ValueError(
            f"{field}: expected exactly one of {list(candidates)!r}, got {present!r}"
        )
    return present[0]


def _context_value(context: Mapping[str, np.ndarray], index: int | None) -> tuple[str, str]:
    if index is None:
        return "no data", "no data"
    if "smod_class" in context:
        settlement = SMOD_NAMES.get(int(context["smod_class"][index]), "no data")
    else:
        settlement = settlement_label(context["ghs_smod_hist"][index])
    key = _exclusive_key(
        context, ("wc_hist", "worldcover_hist"), "context.landcover_key"
    )
    return settlement, landcover_summary(context[key][index])


def _caption_item(inputs: tuple[Any, ...], row: tuple[int, str], config: CaptionDataConfig) -> tuple[dict[str, Any], Any]:
    packed, context, context_index, tile_rows, dataset, inverse = inputs
    instance_id, label = row
    tile_id = f"{int(packed['anchor_zoom'][instance_id])}_{int(packed['anchor_x'][instance_id])}_{int(packed['anchor_y'][instance_id])}"
    tag_start, tag_end = int(packed["tag_ids_ptr"][instance_id]), int(packed["tag_ids_ptr"][instance_id + 1])
    tags = summarize_tags(packed["tag_ids"][tag_start:tag_end], inverse)
    hf_rows = list(tile_rows.get(tile_id, []))
    if len(hf_rows) > 1:
        raise ValueError(
            f"tiles.{tile_id}.hf_indices: expected at most one row, got {hf_rows!r}"
        )
    image = np.asarray(dataset[int(hf_rows[0])]["image"]) if hf_rows else None
    crop = None if image is None else caption_crop(
        image, packed["bbox_px"][instance_id], config.generation.padding_fraction,
        config.generation.min_padding_pixels,
    )
    settlement, landcover = _context_value(context, context_index.get(tile_id))
    output = {
        "inst_local_id": instance_id, "anchor_tile_id": tile_id,
        "source": int(packed["source"][instance_id]),
        "anchor_zoom": int(packed["anchor_zoom"][instance_id]),
        "pixel_area_at_anchor": int(packed["pixel_area_at_anchor"][instance_id]),
        "region_id": int(packed["region_id"][instance_id]), "sample_label": label,
        "tags_str": tags, "caption": "<unparseable>", "prompt": config.generation.prompt,
    }
    request = None if crop is None or min(crop.shape[:2]) < config.generation.min_padding_pixels else (
        caption_prompt(settlement, landcover, tags), Image.fromarray(crop)
    )
    return output, request


def _load_caption_model(config: CaptionDataConfig) -> tuple[Any, Any]:
    from lmdeploy import ChatTemplateConfig, GenerationConfig, TurbomindEngineConfig, pipeline

    backend = TurbomindEngineConfig(
        session_len=config.model.session_length,
        tp=config.model.tensor_parallel,
        cache_max_entry_count=config.model.cache_fraction,
    )
    model = pipeline(
        config.model.name, backend_config=backend,
        chat_template_config=ChatTemplateConfig(model_name="internvl2_5"),
        trust_remote_code=True,
    )
    generation = GenerationConfig(
        max_new_tokens=config.generation.max_new_tokens, top_k=config.generation.top_k,
        top_p=config.generation.top_p, temperature=config.generation.temperature,
    )
    return model, generation


def _caption_response_text(response: Any, identity: Any) -> str:
    if not hasattr(response, "text"):
        raise ValueError(
            f"caption_response[{identity}]: expected .text attribute, "
            f"got {type(response).__name__}"
        )
    return (response.text or "").strip() or "<unparseable>"


def generate_caption_corpus(config: CaptionDataConfig, mode: str) -> list[ArtifactInfo]:
    """Generate one resumable caption shard through the configured model."""
    rows, packed, context, tile_rows, datasets = _load_inputs(config)
    context_key = _exclusive_key(
        context, ("tile_ids", "node_ids"), "context.identity_key"
    )
    context_index = {str(value): i for i, value in enumerate(context[context_key].tolist())}
    dataset, inverse = datasets
    inputs = (packed, context, context_index, tile_rows, dataset, inverse)
    model, generation = _load_caption_model(config)
    output, artifacts = Path(config.output), []
    for start in range(0, len(rows), config.shard.chunk_size):
        chunk = start // config.shard.chunk_size
        path = output / f"shard_{config.shard.index:03d}_chunk_{chunk:05d}.parquet"
        if path.exists() and mode == "resume":
            artifacts.append(atomic_write(path, None, kind="parquet", mode="resume"))
            continue
        items = [_caption_item(inputs, row, config) for row in rows[start : start + config.shard.chunk_size]]
        requests = [request for _, request in items if request is not None]
        responses = model(requests, gen_config=generation) if requests else []
        response_iter = iter(responses)
        for output_row, request in items:
            if request is not None:
                response = next(response_iter)
                output_row["caption"] = _caption_response_text(
                    response, output_row["inst_local_id"]
                )
        artifacts.append(atomic_write(path, pd.DataFrame(row for row, _ in items), kind="parquet", mode=mode))
    return artifacts


def merge_caption_shards(config: CaptionMergeConfig, mode: str) -> ArtifactInfo:
    """Merge configured caption shards with one row per identity."""
    paths = sorted(Path(path) for pattern in config.inputs for path in glob(pattern))
    if not paths:
        raise ValueError(f"inputs: expected matching caption shards, got {list(config.inputs)}")
    frame = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    if config.identity_column not in frame:
        raise ValueError(f"identity_column: expected frame column, got {config.identity_column!r}")
    duplicates = frame.loc[
        frame.duplicated(config.identity_column, keep=False), config.identity_column
    ]
    if not duplicates.empty:
        values = sorted(map(str, duplicates.unique()))
        raise ValueError(
            f"{config.identity_column}: expected unique identities, "
            f"got duplicates {values[:20]}"
        )
    frame = frame.sort_values(config.identity_column)
    return atomic_write(config.output, frame.reset_index(drop=True), kind="parquet", mode=mode)


def _render_figure(rows: list[tuple[np.ndarray, np.ndarray, str, str]], config: CaptionExampleConfig) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as pyplot

    figure, axes = pyplot.subplots(len(rows), 3, figsize=(9.6, 2.55 * len(rows)), squeeze=False,
                                   gridspec_kw={"width_ratios": [1.0, 1.0, 2.3]})
    for index, (image, bbox, tags, caption) in enumerate(rows):
        for axis in axes[index, :2]:
            axis.set_xticks([]); axis.set_yticks([])
        axes[index, 0].imshow(image)
        scale_x, scale_y = image.shape[1] / 256.0, image.shape[0] / 256.0
        axes[index, 0].add_patch(patches.Rectangle(
            (bbox[0] * scale_x, bbox[1] * scale_y), (bbox[2] - bbox[0]) * scale_x,
            (bbox[3] - bbox[1]) * scale_y, fill=False, edgecolor="#e8000d", linewidth=1.8,
        ))
        axes[index, 1].imshow(caption_crop(image, bbox, config.padding_fraction, config.min_padding_pixels))
        axes[index, 2].axis("off")
        axes[index, 2].text(0, 0.97, f"OSM tags:  {tags}", va="top", fontsize=7.4, color="#4a4a4a")
        axes[index, 2].text(0, 0.82, "\n".join(textwrap.wrap(f'"{caption}"', config.wrap)), va="top", fontsize=8.6)
    axes[0, 0].set_title("target tile", fontsize=9); axes[0, 1].set_title("caption image", fontsize=9)
    axes[0, 2].set_title("caption", fontsize=9); figure.tight_layout()
    buffer = io.BytesIO(); figure.savefig(buffer, format=Path(config.output).suffix.lstrip("."), dpi=config.dpi, bbox_inches="tight")
    pyplot.close(figure)
    return buffer.getvalue()


def render_caption_examples(config: CaptionExampleConfig, mode: str) -> ArtifactInfo:
    """Render the configured caption examples as one figure artifact."""
    from datasets import load_from_disk

    captions = pd.read_parquet(config.captions).set_index("inst_local_id")
    packed = dict(np.load(config.instance_metadata, mmap_mode="r", allow_pickle=False))
    tile_frame = pd.read_parquet(config.tiles)
    tile_rows = dict(zip(tile_frame["tile_id"], tile_frame["hf_indices"], strict=True))
    dataset = load_from_disk(config.dataset)
    dataset = dataset["train"] if hasattr(dataset, "keys") and "train" in dataset else dataset
    rows = []
    for instance_id in config.example_ids:
        if instance_id not in captions.index:
            raise ValueError(f"example_ids: expected caption for {instance_id}, got missing")
        caption = captions.loc[instance_id]
        image = np.asarray(dataset[int(list(tile_rows[caption.anchor_tile_id])[0])]["image"])
        rows.append((image, packed["bbox_px"][instance_id], str(caption.tags_str), str(caption.caption).strip('"')))
    return atomic_write(config.output, _render_figure(rows, config), kind="bytes", mode=mode)


__all__ = [
    "caption_crop", "generate_caption_corpus", "keep_tag_pair", "landcover_summary",
    "merge_caption_shards", "render_caption_examples", "settlement_label", "summarize_tags",
]

"""Export deterministic per-case imagery and a hash-addressed manifest."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from geodive.data.crops import crop_query
from geodive.io import atomic_write, sha256_file
from geodive.tree import parent_id, parse_tile_id

PANEL_SIZE = (960, 300)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"input: expected readable JSON, got {path}") from exc


def _case_sources(case: Mapping[str, Any], winners: Mapping[str, Any], elite: Mapping[str, Any]) -> dict:
    query = int(case["query"])
    source = dict(winners.get(str(query), {}))
    for budget in elite.get("budgets", {}).values():
        for candidate in budget.get("cases", []):
            if int(candidate.get("q", -1)) == query:
                source = {**candidate, **source}
                break
    target = case.get("target") or source.get("target") or source.get("target_tile")
    root = case.get("root") or source.get("root") or source.get("root_tile")
    bbox = case.get("bbox") or source.get("bbox")
    if target is None or root is None or bbox is None:
        raise ValueError(f"case {query}: expected root, target, and bbox, got incomplete metadata")
    return {**source, **case, "query": query, "target": str(target), "root": str(root), "bbox": bbox}


def _find_tile(tile: str, roots: Sequence[Path]) -> Path:
    for root in roots:
        for suffix in (".jpg", ".png", ".jpeg"):
            path = root / f"{tile}{suffix}"
            if path.is_file():
                return path
    raise ValueError(f"tile: expected image for {tile}, got missing")


def _open_tile(tile: str, roots: Sequence[Path]) -> Image.Image:
    with Image.open(_find_tile(tile, roots)) as image:
        return image.convert("RGB")


def _chain(root: str, target: str) -> tuple[str, ...]:
    chain = [target]
    while chain[-1] != root:
        parent = parent_id(chain[-1])
        if parent is None:
            raise ValueError(f"target: expected descendant of {root}, got {target}")
        chain.append(parent)
    return tuple(reversed(chain))


def _save_image(path: Path, image: Image.Image, mode: str) -> None:
    if path.exists() and mode == "error":
        raise FileExistsError(f"path: expected absent for mode error, got {path}")
    if path.exists() and mode == "resume":
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=path.suffix, delete=False) as handle:
            temporary = Path(handle.name)
        image.save(temporary, format="PNG", optimize=False, compress_level=9)
        os.replace(temporary, path)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _canonical_crop(tile: Image.Image, bbox: Sequence[float]) -> Image.Image:
    array = crop_query(np.asarray(tile), bbox, preset="image")
    if array is None:
        raise ValueError(f"bbox: expected overlap with target tile, got {list(bbox)}")
    return Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB")


def _fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    copy = image.copy()
    copy.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(copy, ((size[0] - copy.width) // 2, (size[1] - copy.height) // 2))
    return canvas


def _case_panel(metadata: Mapping[str, Any], root: Image.Image, query: Image.Image, target: Image.Image) -> Image.Image:
    panel = Image.new("RGB", PANEL_SIZE, "white")
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default()
    images = ((_fit(query, (250, 250)), 18), (_fit(root, (250, 250)), 355), (_fit(target, (250, 250)), 692))
    for image, x in images:
        panel.paste(image, (x, 36))
        draw.rectangle((x, 36, x + 250, 286), outline="#66717A", width=2)
    draw.text((18, 12), str(metadata.get("label", f"Query {metadata['query']}")), fill="#20272D", font=font)
    draw.text((111, 288), "query", fill="#66717A", font=font)
    draw.text((445, 288), "search root", fill="#66717A", font=font)
    draw.text((786, 288), "target", fill="#66717A", font=font)
    draw.line((280, 160, 345, 160), fill="#0072B2", width=5)
    draw.line((617, 160, 682, 160), fill="#0072B2", width=5)
    return panel


def _export_one(metadata: Mapping[str, Any], tile_roots: Sequence[Path], output: Path, mode: str) -> dict:
    query = int(metadata["query"])
    target_tile = _open_tile(str(metadata["target"]), tile_roots)
    root_tile = _open_tile(str(metadata["root"]), tile_roots)
    query_crop = _canonical_crop(target_tile, metadata["bbox"])
    case_dir = output / f"q{query}"
    chain = _chain(str(metadata["root"]), str(metadata["target"]))
    images = {"query": query_crop, "root": root_tile, "target": target_tile,
              "panel": _case_panel(metadata, root_tile, query_crop, target_tile)}
    for index, tile in enumerate(chain):
        images[f"path_{index:02d}"] = _open_tile(tile, tile_roots)
    hashes = {}
    for name, image in images.items():
        path = case_dir / f"{name}.png"
        _save_image(path, image, mode)
        hashes[name] = sha256_file(path)
    expected_panel = metadata.get("panel_sha256")
    if expected_panel is not None and hashes["panel"] != expected_panel:
        raise ValueError(f"case {query}.panel_sha256: expected {expected_panel}, got {hashes['panel']}")
    return {
        "query": query, "label": metadata.get("label", f"Query {query}"),
        "budget": int(metadata.get("budget", 0)), "root": metadata["root"],
        "target": metadata["target"], "bbox": [float(value) for value in metadata["bbox"]],
        "chain": list(chain), "hashes": hashes,
    }


def export_case_pack(
    case_manifest: Path,
    winners_path: Path,
    elite_path: Path,
    tile_roots: Sequence[Path],
    output: Path,
    *,
    case_ids: Sequence[int] = (),
    mode: str = "error",
) -> dict:
    """Export selected case images and return the hash-addressed pack manifest."""
    specification = _read_json(case_manifest)
    winners = _read_json(winners_path)
    elite = _read_json(elite_path) if elite_path.is_file() else {}
    allowed = set(int(value) for value in case_ids)
    selected = [case for case in specification["cases"] if not allowed or int(case["query"]) in allowed]
    cases = [_case_sources(case, winners, elite) for case in selected]
    records = [_export_one(case, tile_roots, output, mode) for case in cases]
    manifest = {"schema_version": 1, "cases": records}
    atomic_write(output / "manifest.json", manifest, kind="json", mode=mode)
    return manifest


__all__ = ["export_case_pack"]

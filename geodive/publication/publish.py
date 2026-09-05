"""Publish report ledgers and the complete paper-asset manifest."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from geodive.io import ArtifactInfo, atomic_write, portable_path, roots, sha256_file
from geodive.publication.config import ReportConfig
from geodive.publication.inputs import load_json, required_source_paths, source_paths
from geodive.publication.assets import (
    FIGURE_CUSTODY_INPUTS,
    FIGURE_DISPLAY_FILES,
    TABLE_FILES,
    TABLE_INPUTS,
    TABLE_SUPPORT_FILES,
)
from geodive.publication.references import (
    MECHANISM_PROFILE_SOURCES,
    ROUTER_PROFILE_SOURCES,
)

DIRECTORY_SOURCES = {
    "rl_pointer": ("cell_s*_f*.records.npz",),
    "text_results": (
        "gallery_s74_ext.json",
        "tower_clip_vitl14_s74.json",
        "tower_openclip_vitl14_s74.json",
        "tower_remoteclip_vitl14_s74.json",
        "tower_georsclip_vitl14_s74.json",
        "siglip2_s74.json",
        "rlp_cells/s*f*.records.npz",
    ),
    "encoders": (
        "enc_frozen_dinov3.json",
        "enc_georsclip_vitl14.json",
        "enc_remoteclip_vitl14.json",
        "enc_dinov2_vitl14.json",
        "enc_clip_vitb32.json",
    ),
    "main_controls": ("subsample_cv.json", "coarse_level_cv.json", "cascade_cv.json"),
    "zoomeye": ("ranking_harmonized.json", "ranking_harmonized_completion16_r2.json"),
}
REPO_ROOT = Path(__file__).parents[2]


def _roots(config: ReportConfig) -> dict[str, Path]:
    return {
        "data": roots().data,
        "results": roots().results,
        "repo": REPO_ROOT,
    }


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    output = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            field = f"{prefix}.{key}" if prefix else str(key)
            output.update(_flatten(child, field))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, child in enumerate(value):
            output.update(_flatten(child, f"{prefix}[{index}]"))
    else:
        output[prefix] = value
    return output


def _m_t3_cells(data: Mapping[str, Any]) -> dict[str, Any]:
    cells = {f"n.{key}": value for key, value in data["bucket_counts"].items()}
    cells["n.all"] = sum(data["bucket_counts"].values())
    for arm, buckets in data["table"].items():
        for bucket, cell in buckets.items():
            cells[f"{arm}.{bucket}.R@10"] = cell["R@10"]
    return cells


def _s_t1_cells(data: Mapping[str, Any]) -> dict[str, Any]:
    return {
        f"{budget}.{arm}.{metric}": cell[metric]
        for budget, arms in data["rows"].items()
        for arm, cell in arms.items()
        for metric in ("reach", "R@50")
    }


def _s_t7_cells(data: Mapping[str, Any]) -> dict[str, Any]:
    return {
        f"{budget}.{metric}": cell[metric]
        for budget, cell in data["table"].items()
        for metric in ("reach", "native_R@10", "cosine_R@10")
    }


def _s_t6_cells(data: Mapping[str, Any]) -> dict[str, Any]:
    fields = ("n_geometric_mean", "kappa_blom", "kappa_emp", "mean_gap", "q99_gap")
    return {f"{bucket}.{field}": cell[field] for bucket, cell in data["rows"].items() for field in fields}


def _s_t8_cells(data: Mapping[str, Any]) -> dict[str, Any]:
    fields = ("reach", "R@1", "R@10")
    cells = {
        f"reference.{budget}.{field}": cell[field] for budget, cell in data["reference"].items() for field in fields
    }
    for arm, budgets in data["rows"].items():
        for budget, cell in budgets.items():
            for field in fields:
                cells[f"{arm}.{budget}.{field}"] = cell[field]
            for field in ("delta", "ci_lo", "ci_hi"):
                cells[f"{arm}.{budget}.{field}"] = cell["paired"][field]
            if "seconds_per_query" in cell:
                cells[f"{arm}.{budget}.seconds_per_query"] = cell["seconds_per_query"]
    for arm, budgets in data["timing"].items():
        for budget, value in budgets.items():
            cells[f"{arm}.{budget}.seconds_per_query"] = value
    return cells


def _s_t9_cells(data: Mapping[str, Any]) -> dict[str, Any]:
    cells = {}
    for name in ("beam_16", "beam_64", "beam_128", "beam_512"):
        row = data["rows"][name]
        for field in ("enc_pct", "reach", "R@10"):
            cells[f"{name}.{field}"] = row["beam"][field]
        cells[f"{name}.reference_R@10"] = row["bestfirst"]["R@10"]
    for name, budgets in (
        ("greedy", ("5.0",)),
        ("attention", ("10.0",)),
        ("levelsync", ("5.0", "10.0", "25.0")),
        ("zoomsearch", ("10.0",)),
    ):
        row = data["rows"][name]
        for budget in budgets:
            cells[f"{name}.{budget}.enc_pct"] = row["enc_pct"][budget]
            for field in ("reach", "R@10"):
                cells[f"{name}.{budget}.{field}"] = row["method"][budget][field]
            cells[f"{name}.{budget}.reference_R@10"] = row["reference"][budget]["R@10"]
    return cells


def _s_t10_cells(data: Mapping[str, Any]) -> dict[str, Any]:
    cells = {"meta.leaves." + str(depth): 4**depth for depth in range(3, 8)}
    for depth in range(3, 8):
        for arm in ("cosine", "size_lift"):
            for budget in (2, 5, 10):
                key = f"{depth}/{arm}/reach@{budget}"
                cells[key] = data["summary"][key]["mean"]
    return cells


def _ledger_cells(name: str, data: Mapping[str, Any]) -> dict[str, Any]:
    if name == "m_t3":
        return _m_t3_cells(data)
    if name == "s_t1":
        return _s_t1_cells(data)
    if name == "s_t7":
        return _s_t7_cells(data)
    if name == "s_t6":
        return _s_t6_cells(data)
    if name == "s_t8":
        return _s_t8_cells(data)
    if name == "s_t9":
        return _s_t9_cells(data)
    if name == "s_t10":
        return _s_t10_cells(data)
    return {
        key: value
        for key, value in _flatten(data).items()
        if isinstance(value, (int, float, str)) and key != "schema_version"
    }


def _literal(name: str, key: str, value: Any) -> str:
    if name == "m_t3":
        return f"{int(value):,}" if key.startswith("n.") else f"{float(value):.1f}"
    if name == "s_t1":
        return f"{float(value):.2f}"
    if name == "s_t6":
        return f"{int(value):d}" if key.endswith("n_geometric_mean") else f"{float(value):.3f}"
    if name == "s_t7":
        return str(int(value))
    if name == "s_t8":
        if key.endswith("seconds_per_query"):
            return f"{float(value):.4f}" if key.startswith(("otm.", "vas.")) else f"{float(value):.3f}"
        if key.endswith(("delta", "ci_lo", "ci_hi")):
            return f"{float(value):+.2f}"
        return f"{float(value):.2f}"
    if name == "s_t9":
        return f"{float(value):.2f}"
    if name == "s_t10":
        if key.startswith("meta.leaves"):
            return f"{int(value):,}"
        return "100" if math.isclose(float(value), 100.0) else f"{float(value):.1f}"
    return str(value)


def build_ledgers(config: ReportConfig, mode: str) -> dict[str, ArtifactInfo]:
    """Write one literal-cell ledger for every configured inline table."""
    root = Path(config.output)
    output = {}
    for name in config.inline_ledgers:
        source = TABLE_INPUTS[name.upper().replace("_", "-")]
        data = load_json(root / "inputs" / f"{source}.json")
        cells = _ledger_cells(name, data)
        payload = {
            "schema_version": 1,
            "asset": name.upper().replace("_", "-"),
            "profile": config.profile,
            "count": len(cells),
            "cells": cells,
            "literals": {key: _literal(name, key, value) for key, value in cells.items()},
        }
        output[name] = atomic_write(root / "ledgers" / f"{name}.json", payload, kind="json", mode=mode)
    return output


def _artifact(path: Path, *, external: bool = False) -> dict[str, Any]:
    return {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size, "external": external}


def _producer(asset: str) -> dict[str, str]:
    if asset in FIGURE_DISPLAY_FILES:
        return {"script": "paper/figures.py", "config": "paper/configs/figures.yaml"}
    if asset.startswith("U-"):
        producers = {
            "U-1": ("train/train.py", "train/config.yaml"),
            "U-2": ("run/cache.py", "run/configs/cache_image.yaml"),
            "U-3": ("run/descent.py", "run/configs/text_descent_gallery_s74.yaml"),
            "U-4": ("run/descent.py", "run/configs/descent_mechanisms.yaml"),
            # U-5 names the router recipe; lineage rows also identify its budget and adaptive inputs.
            "U-5": ("run/descent.py", "run/configs/descent_router.yaml"),
        }
        script, config = producers[asset]
        return {"script": script, "config": config}
    return {"script": "paper/tables.py", "config": "paper/configs/tables.yaml"}


def _external_inputs(config: ReportConfig, paths: Mapping[str, Path]) -> list[dict[str, Any]]:
    mechanism_patterns = {}
    for sources in MECHANISM_PROFILE_SOURCES.values():
        for source in sources:
            if source.filename:
                mechanism_patterns.setdefault(source.source_key, set()).add(source.filename)
    directory_sources = {
        **DIRECTORY_SOURCES,
        **{key: tuple(sorted(values)) for key, values in mechanism_patterns.items()},
    }
    profile_keys = {
        profile: {
            *(source.source_key for source in MECHANISM_PROFILE_SOURCES[profile]),
            *(source.cell_key for source in ROUTER_PROFILE_SOURCES[profile]),
            *(source.record_key for source in ROUTER_PROFILE_SOURCES[profile]),
        }
        for profile in ("submitted", "camera_ready")
    }
    rows, required = [], set(required_source_paths(config))
    for name, path in paths.items():
        candidates = []
        if name in directory_sources:
            for pattern in directory_sources[name]:
                matches = sorted(path.glob(pattern))
                if not matches and name in required:
                    raise ValueError(f"bundle_inputs.{name}: expected a match for {pattern}, got none")
                candidates.extend(matches)
        else:
            candidates.append(path)
        mapped = [profile for profile, keys in profile_keys.items() if name in keys]
        required_profiles = mapped or ["submitted", "camera_ready"]
        for candidate in candidates:
            available = name in required and candidate.is_file()
            rows.append(
                {
                    "name": name,
                    "path": str(candidate),
                    "available": available,
                    "bytes": candidate.stat().st_size if available else None,
                    "sha256": sha256_file(candidate) if available else None,
                    "required_profiles": required_profiles,
                    "consumers": ["report", "verify"],
                }
            )
    return rows


def _asset_artifacts(
    asset: str,
    root: Path,
    paths: Mapping[str, Path],
    config: ReportConfig,
) -> list[dict[str, Any]]:
    if asset in FIGURE_DISPLAY_FILES:
        path = root / "reference_figures" / f"{asset.lower().replace('-', '_')}.pdf"
        artifacts = [_artifact(path)]
        input_name = FIGURE_CUSTODY_INPUTS.get(asset)
        if input_name is not None:
            input_path = root / "inputs" / f"{input_name}.json"
            if not input_path.is_file():
                raise ValueError(f"{asset}.custody: expected {input_path}, got missing")
            artifacts.append(_artifact(input_path))
        return artifacts
    if asset in TABLE_INPUTS:
        items = [_artifact(root / "inputs" / f"{TABLE_INPUTS[asset]}.json")]
        items.extend(_artifact(root / relative) for relative in TABLE_SUPPORT_FILES.get(asset, ()))
        if asset in TABLE_FILES:
            filename = f"{TABLE_FILES[asset]}.tex"
            items.append(_artifact(root / "tables" / filename))
            items.append(_artifact(root / config.reference_tables / filename))
        ledger = root / "ledgers" / f"{asset.lower().replace('-', '_')}.json"
        if ledger.is_file():
            items.append(_artifact(ledger))
            frozen = root / config.reference_ledgers / ledger.name
            if frozen.is_file():
                items.append(_artifact(frozen))
        return items
    if asset.startswith("S-P"):
        return [_artifact(root / "sources.json"), _artifact(root / "inputs" / "prose_controls.json")]
    universal = {
        "U-1": ("training_recipe",),
        "U-2": ("bound_cache",),
        "U-3": (),
        "U-4": ("mechanism_records",),
        "U-5": ("router_records", "budget_records", "adaptive_records"),
    }
    if asset == "U-3":
        return [_artifact(paths["text_results"] / "gallery_s74_ext.json", external=True)]
    return [_artifact(paths[name], external=True) for name in universal[asset]]


def build_manifest(config: ReportConfig, mode: str) -> ArtifactInfo:
    """Fill the fixed asset registry with hashes, sizes, producers, and consumers."""
    root, paths = Path(config.output), source_paths(config)
    ids = (
        *FIGURE_DISPLAY_FILES,
        *TABLE_INPUTS,
        *(f"S-P{index}" for index in range(1, 7)),
        *(f"U-{index}" for index in range(1, 6)),
    )
    assets = {}
    for asset in ids:
        artifacts = _asset_artifacts(asset, root, paths, config)
        for artifact in artifacts:
            artifact["consumers"] = [asset]
        assets[asset] = {"producer": _producer(asset), "artifacts": artifacts}
    payload = {
        "schema_version": 1,
        "profile": config.profile,
        "assets": assets,
        "consumers": {
            name: [asset for asset, input_name in TABLE_INPUTS.items() if input_name == name]
            for name in TABLE_INPUTS.values()
        },
        "external_inputs": _external_inputs(config, paths),
    }
    roots = _roots(config)
    for entry in payload["assets"].values():
        for artifact in entry["artifacts"]:
            artifact["path"] = portable_path(artifact["path"], roots)
    for source in payload["external_inputs"]:
        source["path"] = portable_path(source["path"], roots)
    return atomic_write(root / config.manifest, payload, kind="json", mode=mode)


__all__ = ["build_ledgers", "build_manifest"]

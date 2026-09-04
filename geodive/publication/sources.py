"""Trace prose numbers and publication profile values to their source fields."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from geodive.io import ArtifactInfo, atomic_write, portable_path, roots, sha256_file
from geodive.publication.config import ReportConfig
from geodive.publication.inputs import load_json, source_paths
from geodive.publication.assets import PROSE_FIELDS
from geodive.publication.references import mechanism_source_rows, router_source_rows


UNRESOLVED_WAIVERS = MappingProxyType(
    {
        ("S-P2", "learned_stop.encode_range"): "source artifact is not in the local compact bundle",
        ("S-P4", "continental_tile_counts"): "source calculation is not in the published artifact bundle",
    }
)


def _numeric_fields(value: Any, prefix: str = "") -> list[dict[str, Any]]:
    rows = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            field = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(_numeric_fields(child, field))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, child in enumerate(value):
            rows.extend(_numeric_fields(child, f"{prefix}[{index}]"))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        rows.append({"field": prefix, "value": value})
    return rows


def _at(value: Mapping[str, Any], field: Sequence[str]) -> Any:
    current: Any = value
    for key in field:
        current = current[key]
    return current


def _source_record(name: str, path: Path, fields: Sequence[Sequence[str]]) -> dict[str, Any]:
    base = {"name": name, "path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    if path.suffix == ".json":
        source, selected = load_json(path), []
        for field in fields:
            selected.extend(_numeric_fields(_at(source, field), ".".join(field)))
        base["numeric_fields"] = selected
    else:
        base["numeric_fields"] = []
    return base


def _camera_ready_flags() -> list[dict[str, Any]]:
    return [
        {
            "field": "m_f3.bc_r10_5",
            "submitted": 49.9,
            "camera_ready": 49.91,
            "source": "rl_pointer",
            "source_kind": "directory",
        },
        {
            "field": "s_t3.input_basis",
            "submitted": "submitted",
            "camera_ready": "unified",
            "source": "encoders",
            "source_kind": "directory",
        },
        {
            "field": "s_t4.input_basis",
            "submitted": "submitted",
            "camera_ready": "unified",
            "source": "router_records",
            "source_kind": "file",
        },
        {
            "field": "s_t9.reference_cap",
            "submitted": "whole_child_batch",
            "camera_ready": "exact_cap",
            "source": "mechanism_exact_cap",
            "source_kind": "file",
        },
        {
            "field": "s_t5.cascade_tflops",
            "submitted": 551,
            "camera_ready": 367,
            "source": "report.costs",
            "source_kind": "builtin",
        },
        {
            "field": "m_t2.exhaustive_maxsim_label",
            "submitted": "MaxSim",
            "camera_ready": "MaxSim (cosine top 200)",
            "source": "exhaustive_maxsim",
            "source_kind": "file",
        },
        {
            "field": "text.query_count",
            "submitted": 4000,
            "camera_ready": 4522,
            "source": "text_results",
            "source_kind": "directory",
        },
    ]


def unresolved_rows() -> list[dict[str, str]]:
    """Return unresolved source rows in frozen payload order."""
    return [{"asset": asset, "field": field, "reason": reason} for (asset, field), reason in UNRESOLVED_WAIVERS.items()]


def write_sources(config: ReportConfig, mode: str) -> ArtifactInfo:
    """Write the source field of every prose number and every profile flag."""
    paths = source_paths(config)
    assets = {}
    for asset, sources in PROSE_FIELDS.items():
        assets[asset] = [_source_record(name, paths[name], fields) for name, fields in sources.items()]
    derived = Path(config.output) / "inputs" / "m_t3_size_strata.json"
    assets["S-P5"].append(_source_record("size_strata", derived, (("bucket_counts",),)))
    costs = Path(config.output) / "inputs" / "s_t5_main_full.json"
    assets["S-P4"].append(_source_record("costs", costs, (("costs",),)))
    payload = {
        "schema_version": 1,
        "profile": config.profile,
        "prose": assets,
        "unresolved": unresolved_rows(),
        "camera_ready_flags": _camera_ready_flags(),
        "profile_sources": {
            "router": router_source_rows(config.profile),
            "mechanisms": mechanism_source_rows(config.profile),
        },
    }
    path_roots = {
        "data": roots().data,
        "results": roots().results,
        "repo": Path(__file__).parents[2],
    }
    for records in assets.values():
        for record in records:
            record["path"] = portable_path(record["path"], path_roots)
    return atomic_write(Path(config.output) / config.sources, payload, kind="json", mode=mode)


__all__ = ["UNRESOLVED_WAIVERS", "write_sources", "unresolved_rows"]

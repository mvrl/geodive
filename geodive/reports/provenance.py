"""Trace prose numbers and profile-controlled corrections to their source fields."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from geodive.io import ArtifactInfo, atomic_write, portable_path, roots, sha256_file
from geodive.report_config import ReportConfig
from geodive.reports.aggregates import load_json, source_paths
from geodive.reports.numbers_gate import mechanism_source_rows, router_source_rows

PROSE_FIELDS = {
    "S-P1": {"mechanism_summary": (("table",),),
             "head_decomposition": (("delta_sizeaware_minus_c_n",),),
             "n_counterfactual": (("delta_vs_true_n",),)},
    "S-P2": {"direct_l2_control": (("fit",),), "bound_admissibility": (("arms",),),
             "adaptive_summary": (("table",),), "adaptive_stopk": (("selection",),),
             "adaptive_oracle": (("val_selected",), ("tau0",)),
             "closure": (("metrics",), ("exact_rank_comparison",), ("tie_rate",)),
             "sampled_target": (("primary",),)},
    "S-P3": {"overlap": (("population",), ("headline_metrics",), ("verdict",)),
             "adapter_pool": (("metadata",), ("_systems_measurements_heldout_pool",)),
             "embargo_comparison": (("bootstrap",), ("rows",)),
             "seed_variance": (("summary",),), "training_recipe": (("config",),)},
    "S-P4": {"latency": (("latency_summary_seconds",),),
             "ann": (("amortized_seconds_convention",),)},
    "S-P5": {"router_summary": (("paired", "zoomeye_b00", "5.0"),)},
    "S-P6": {"rerank_canonical": (("table",), ("paired_maxsim_vs_plain",)),
             "rerank_maxsim": (("table",),), "rerank_plain": (("table",),)},
}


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
    base = {"name": name, "path": str(path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size}
    if path.suffix == ".json":
        source, selected = load_json(path), []
        for field in fields:
            selected.extend(_numeric_fields(_at(source, field), ".".join(field)))
        base["numeric_fields"] = selected
    else:
        base["numeric_fields"] = []
    return base


def _camera_ready_flags(paths: Mapping[str, Path]) -> list[dict[str, Any]]:
    return [
        {"field": "m_f3.bc_r10_5", "submitted": 49.9, "camera_ready": 49.91,
         "source": "rl_pointer", "available": paths["rl_pointer"].is_dir()},
        {"field": "s_t3.input_basis", "submitted": "submitted",
         "camera_ready": "unified", "source": "encoders", "available": paths["encoders"].is_dir()},
        {"field": "s_t4.input_basis", "submitted": "submitted",
         "camera_ready": "unified", "source": "router_records",
         "available": paths["router_records"].is_file()},
        {"field": "s_t9.reference_cap", "submitted": "whole_child_batch",
         "camera_ready": "exact_cap", "source": "mechanism_exact_cap",
         "available": paths["mechanism_exact_cap"].is_file()},
        {"field": "s_t5.cascade_tflops", "submitted": 551,
         "camera_ready": 367, "source": "report.costs", "available": True},
        {"field": "m_t2.exhaustive_maxsim_label", "submitted": "MaxSim",
         "camera_ready": "MaxSim (cosine top 200)", "source": "exhaustive_maxsim",
         "available": paths["exhaustive_maxsim"].is_file()},
        {"field": "text.query_count", "submitted": 4000,
         "camera_ready": 4522, "source": "text_results",
         "available": paths["text_results"].is_dir()},
    ]


def build_provenance(config: ReportConfig, mode: str) -> ArtifactInfo:
    """Write source-field provenance for all prose sections and profile flags."""
    paths = source_paths(config)
    assets = {}
    for asset, sources in PROSE_FIELDS.items():
        assets[asset] = [_source_record(name, paths[name], fields)
                         for name, fields in sources.items()]
    derived = Path(config.output) / "inputs" / "m_t3_size_strata.json"
    assets["S-P5"].append(_source_record("size_strata", derived, (("bucket_counts",),)))
    costs = Path(config.output) / "inputs" / "s_t5_main_full.json"
    assets["S-P4"].append(_source_record("costs", costs, (("costs",),)))
    unresolved = [
        {"asset": "S-P2", "field": "learned_stop.encode_range",
         "reason": "source artifact is not in the local compact bundle"},
        {"asset": "S-P4", "field": "continental_tile_counts",
         "reason": "source calculation is not in the published artifact bundle"},
    ]
    payload = {
        "schema_version": 1, "profile": config.profile, "prose": assets,
        "unresolved": unresolved, "camera_ready_flags": _camera_ready_flags(paths),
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
    return atomic_write(Path(config.output) / config.provenance, payload, kind="json", mode=mode)


__all__ = ["PROSE_FIELDS", "build_provenance"]

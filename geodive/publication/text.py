"""Load text-result tables and aggregate pointer-policy records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from geodive.io import ArtifactInfo, atomic_write
from geodive.text_config import TextReportConfig

POINTER_ARMS = ("rl_pointer_bc", "rl_pointer_ctrl")
POINTER_K = (1, 5, 10, 25, 50, 100)
ENCODER_FILES = {
    "clip": "tower_clip_vitl14_s74.json",
    "openclip": "tower_openclip_vitl14_s74.json",
    "remoteclip": "tower_remoteclip_vitl14_s74.json",
    "georsclip": "tower_georsclip_vitl14_s74.json",
    "siglip2": "siglip2_s74.json",
    "adapted": "gallery_s74_ext.json",
}


def load_text_result(path: str | Path) -> dict[str, Any]:
    """Load one result JSON with a mapping-valued table."""
    source = Path(path)
    try:
        result = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"result: expected readable JSON, got {source}") from exc
    if not isinstance(result, dict) or not isinstance(result.get("table"), dict):
        raise ValueError(f"result.table: expected mapping, got {source}")
    return result


def _cell(table: Mapping[str, Any], arm: str, budget: float, metric: str) -> float:
    try:
        return float(table[arm][str(float(budget))][metric])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"cell: expected {arm}/{float(budget)}/{metric}, got missing") from exc


def main_text_cells(root: str | Path) -> dict[str, float]:
    """Derive the main text-retrieval operating-point cells."""
    base = Path(root)
    table = load_text_result(base / "gallery_s74_ext.json")["table"]
    adaptive = load_text_result(base / "adaptive_s74.json")["table"]["sizeaware"]
    return {
        "cosine_r10_10": _cell(table, "cosine", 10, "R@10"),
        "sizeaware_r10_10": _cell(table, "sizeaware", 10, "R@10"),
        "sizeaware_r50_10": _cell(table, "sizeaware", 10, "R@50"),
        "exhaustive_r10": _cell(table, "oracle", 25, "R@10"),
        "adaptive_encode": float(adaptive["avg_encode_pct"]),
        "adaptive_r10": float(adaptive["R@10"]),
    }


def ablation_text_cells(root: str | Path) -> dict[str, float]:
    """Derive the ten-percent priority-signal ablation cells."""
    table = load_text_result(Path(root) / "ablation_text_s74.json")["table"]
    return {
        "variance_r10": _cell(table, "variance_fixedk", 10, "R@10"),
        "zoom_r10": _cell(table, "zoomaware", 10, "R@10"),
        "direct_r10": _cell(table, "direct_pinball", 10, "R@10"),
        "sizeaware_r10": _cell(table, "sizeaware", 10, "R@10"),
    }


def encoder_text_rows(root: str | Path) -> dict[str, dict[str, float]]:
    """Derive aligned text-tower rows from their descent summaries."""
    rows = {}
    for name, filename in ENCODER_FILES.items():
        table = load_text_result(Path(root) / filename)["table"]
        cosine = _cell(table, "cosine", 10, "R@50")
        sizeaware = _cell(table, "sizeaware", 10, "R@50")
        rows[name] = {
            "exhaustive_r50": _cell(table, "oracle", 25, "R@50"),
            "cosine_r50": cosine,
            "direct_r50": _cell(table, "direct_pinball", 10, "R@50"),
            "sizeaware_r50": sizeaware,
            "sizeaware_delta": sizeaware - cosine,
        }
    return rows


def ten_text_cells(root: str | Path) -> dict[str, float]:
    """Return ten fixed cells spanning the three text result panels."""
    main, ablation, encoders = main_text_cells(root), ablation_text_cells(root), encoder_text_rows(root)
    return {
        "main.cosine_r10_10": main["cosine_r10_10"],
        "main.sizeaware_r10_10": main["sizeaware_r10_10"],
        "main.sizeaware_r50_10": main["sizeaware_r50_10"],
        "main.exhaustive_r10": main["exhaustive_r10"],
        "main.adaptive_encode": main["adaptive_encode"],
        "main.adaptive_r10": main["adaptive_r10"],
        "ablation.variance_r10": ablation["variance_r10"],
        "ablation.zoom_r10": ablation["zoom_r10"],
        "encoders.georsclip_sizeaware_r50": encoders["georsclip"]["sizeaware_r50"],
        "encoders.adapted_delta_r50": encoders["adapted"]["sizeaware_delta"],
    }


def _cell_records(path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    fields = ("seed", "fold", "query", "pct", "reached", "rank", "arm")
    try:
        with np.load(path, allow_pickle=False) as arrays:
            values = {field: np.asarray(arrays[field]) for field in fields}
            arms = [str(value) for value in arrays["arms"].tolist()]
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"records: expected pointer record arrays, got {path}") from exc
    lengths = {len(value) for value in values.values()}
    if len(lengths) != 1:
        raise ValueError(f"records: expected aligned arrays, got lengths {sorted(lengths)}")
    return values, arms


def _metrics(reached: np.ndarray, rank: np.ndarray) -> dict[str, float | int]:
    reached = np.asarray(reached, dtype=np.bool_)
    result: dict[str, float | int] = {"n": len(reached), "reach": 100 * float(reached.mean())}
    for k in POINTER_K:
        result[f"R@{k}"] = 100 * float((reached & (rank <= k)).mean())
    return result


def _validate_cell_summary(path: Path, values: Mapping[str, np.ndarray], arms: list[str]) -> None:
    summary_path = path.with_name(path.name.removesuffix(".records.npz") + ".json")
    summary = load_text_result(summary_path)["table"]
    for arm_name in POINTER_ARMS:
        arm_id = arms.index(arm_name)
        for budget in sorted(set(values["pct"].tolist())):
            mask = (values["arm"] == arm_id) & (values["pct"] == budget)
            computed = _metrics(values["reached"][mask], values["rank"][mask])
            budget_key = str(int(budget))
            for metric in ("reach", "R@10"):
                actual = float(summary[arm_name][budget_key][metric])
                if abs(float(computed[metric]) - actual) > 1e-9:
                    raise ValueError(
                        f"cell.{arm_name}.{budget_key}.{metric}: expected {actual}, got {computed[metric]}"
                    )


def _collect_pointer_records(config: TextReportConfig) -> dict[str, list[np.ndarray]]:
    collected = {field: [] for field in ("seed", "fold", "query", "pct", "reached", "rank", "arm_name")}
    root = Path(config.input_root) / config.cells_dir
    for seed in config.seeds:
        for fold in config.folds:
            path = root / f"s{seed}f{fold}.records.npz"
            values, arms = _cell_records(path)
            if set(values["seed"].tolist()) != {seed} or set(values["fold"].tolist()) != {fold}:
                raise ValueError(f"records identity: expected seed/fold {(seed, fold)}, got mismatch")
            _validate_cell_summary(path, values, arms)
            keep = np.isin(values["arm"], [arms.index(name) for name in POINTER_ARMS])
            for field in ("seed", "fold", "query", "pct", "reached", "rank"):
                collected[field].append(values[field][keep])
            collected["arm_name"].append(np.asarray([arms[int(value)] for value in values["arm"][keep]]))
    return collected


def _pool_pointer(config: TextReportConfig, collected: Mapping[str, list[np.ndarray]]) -> dict[str, Any]:
    values = {field: np.concatenate(chunks) for field, chunks in collected.items()}
    reference_queries: dict[int, set[int]] = {}
    for seed in config.seeds:
        queries = set(values["query"][values["seed"] == seed].tolist())
        if len(queries) != config.expected_queries:
            raise ValueError(f"seed.{seed}.queries: expected {config.expected_queries}, got {len(queries)}")
        reference_queries[seed] = queries
    table = {}
    for arm_name in POINTER_ARMS:
        table[arm_name] = {}
        for budget in config.budget_pcts:
            mask = (values["arm_name"] == arm_name) & (values["pct"] == budget)
            expected = config.expected_queries * len(config.seeds)
            if int(mask.sum()) != expected:
                raise ValueError(f"{arm_name}.{budget}.n: expected {expected}, got {int(mask.sum())}")
            for seed in config.seeds:
                seed_mask = mask & (values["seed"] == seed)
                actual_queries = values["query"][seed_mask].tolist()
                if len(actual_queries) != config.expected_queries or set(actual_queries) != reference_queries[seed]:
                    raise ValueError(
                        f"{arm_name}.{budget}.seed.{seed}: expected complete query partition, got mismatch"
                    )
            metrics = _metrics(values["reached"][mask], values["rank"][mask])
            table[arm_name][str(float(budget))] = {
                key: value if key == "n" else round(float(value), 6) for key, value in metrics.items()
            }
    return table


def aggregate_rlp_text(config: TextReportConfig, mode: str) -> ArtifactInfo:
    """Validate and pool the configured pointer-policy cell records."""
    table = _pool_pointer(config, _collect_pointer_records(config))
    payload = {
        "meta": {
            "method": "pooled pointer record counts",
            "queries": config.expected_queries,
            "seeds": list(config.seeds),
            "folds": list(config.folds),
        },
        "table": table,
    }
    return atomic_write(config.output, payload, kind="json", mode=mode)


__all__ = [
    "ablation_text_cells",
    "aggregate_rlp_text",
    "encoder_text_rows",
    "load_text_result",
    "main_text_cells",
    "ten_text_cells",
]

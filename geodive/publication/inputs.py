"""Load and resolve the artifact inputs consumed by publication builders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from geodive.io import roots
from geodive.publication.config import ReportConfig

CAMERA_READY_ONLY_INPUTS = frozenset({"mechanism_exact_cap"})


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a mapping-valued JSON artifact."""
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"input: expected readable JSON, got {source}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"input: expected JSON mapping, got {type(value).__name__}")
    return value


def source_paths(config: ReportConfig) -> dict[str, Path]:
    """Resolve configured inputs beneath the data root."""
    root = roots().data
    return {name: root / value for name, value in config.bundle_inputs.items()}


def required_source_paths(config: ReportConfig) -> dict[str, Path]:
    """Return inputs that must exist for the selected publication profile."""
    paths = source_paths(config)
    if config.profile == "camera_ready":
        return paths
    return {name: path for name, path in paths.items() if name not in CAMERA_READY_ONLY_INPUTS}


def _decode(values: np.ndarray) -> tuple[str, ...]:
    return tuple(
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in values.tolist()
    )


def load_records(path: str | Path) -> dict[str, Any]:
    """Load only scalar columns shared by persisted report records."""
    source = Path(path)
    try:
        with np.load(source, allow_pickle=False) as archive:
            arms = _decode(np.asarray(archive["arms"]))
            budget_key = "pct" if "pct" in archive.files else "budget_pct"
            fields = ("seed", "query", "site", "arm", "reached")
            output = {name: np.asarray(archive[name]) for name in fields}
            if "fold" in archive.files:
                output["fold"] = np.asarray(archive["fold"])
            if "policy_ms_query" in archive.files:
                output["policy_ms_query"] = np.asarray(archive["policy_ms_query"], dtype=np.float64)
            output["budget"] = np.asarray(archive[budget_key], dtype=np.float64)
            rank_key = "rank" if "rank" in archive.files else "plain_rank"
            output["rank"] = np.asarray(archive[rank_key], dtype=np.int64)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"records: expected scalar report columns, got {source}") from exc
    lengths = {len(value) for value in output.values()}
    if len(lengths) != 1:
        raise ValueError(f"records: expected aligned columns, got lengths {sorted(lengths)}")
    output.update({"arms": arms, "path": str(source)})
    return output


__all__ = [
    "CAMERA_READY_ONLY_INPUTS", "load_json", "load_records", "required_source_paths",
    "source_paths",
]

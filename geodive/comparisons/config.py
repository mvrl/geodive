"""Define and load typed comparison configurations."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from geodive.comparisons.registry import COMPARISON_PRESETS
from geodive.comparisons.rl_pointer.recipe import PointerRecipe
from geodive.config import (
    ConfigError,
    ScriptConfig,
    load_typed_config,
    validate_positive_integer,
)


LLAVA_MODEL = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
LLAVA_REVISION = "0d50680527681998e456c7b78950205bedd8a068"
QWEN3_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
ZOOMEYE_ENGINES = {
    LLAVA_MODEL: LLAVA_REVISION,
    QWEN3_MODEL: QWEN3_REVISION,
}
_ZOOMEYE_PRESET_ENGINES = {
    "zoomeye.llava_caption_first_tiles4": LLAVA_MODEL,
    "zoomeye.qwen3_caption_first_tiles4": QWEN3_MODEL,
}
_DERIVED_ZOOMEYE_KEYS = ("engine", "model_revision", "kind", "tiles")


@dataclass(frozen=True)
class ZoomEyeParameters:
    """Configure one caption-first, branching-four ZoomEye run."""

    kind: str
    engine: str
    model_revision: str
    endpoint: str
    api_key: str
    manifest: str
    cache: str
    imagery: str
    query_indices: tuple[int, ...]
    budget_pcts: tuple[float, ...]
    query_concurrency: int
    request_concurrency: int
    timeout_seconds: float
    tiles: int
    k_values: tuple[int, ...]


@dataclass(frozen=True, kw_only=True)
class CompareConfig(ScriptConfig):
    """Configure one registered comparison experiment."""

    preset: str
    timed: bool
    parameters: Mapping[str, Any]


def _validate_zoomeye(config: Any) -> None:
    values = config.parameters
    parameters = ZoomEyeParameters(
        kind=str(values["kind"]),
        engine=str(values["engine"]),
        model_revision=str(values["model_revision"]),
        endpoint=str(values["endpoint"]),
        api_key=str(values["api_key"]),
        manifest=str(values["manifest"]),
        cache=str(values["cache"]),
        imagery=str(values["imagery"]),
        query_indices=tuple(int(value) for value in values["query_indices"]),
        budget_pcts=tuple(float(value) for value in values["budget_pcts"]),
        query_concurrency=int(values["query_concurrency"]),
        request_concurrency=int(values["request_concurrency"]),
        timeout_seconds=float(values["timeout_seconds"]),
        tiles=int(values["tiles"]),
        k_values=tuple(int(value) for value in values["k_values"]),
    )
    if parameters.kind != "zoomeye":
        raise ConfigError(f"parameters.kind: expected zoomeye, got {parameters.kind!r}")
    revision = ZOOMEYE_ENGINES.get(parameters.engine)
    if revision is None:
        raise ConfigError(f"parameters.engine: expected registered ZoomEye engine, got {parameters.engine!r}")
    if parameters.model_revision != revision:
        raise ConfigError(f"parameters.model_revision: expected {revision}, got {parameters.model_revision}")
    if not parameters.query_indices or len(parameters.query_indices) != len(set(parameters.query_indices)):
        raise ConfigError(f"parameters.query_indices: expected unique non-empty values, got {parameters.query_indices}")
    if any(index < 0 for index in parameters.query_indices):
        raise ConfigError(f"parameters.query_indices: expected non-negative values, got {parameters.query_indices}")
    if parameters.budget_pcts != (5.0, 10.0, 25.0):
        raise ConfigError(f"parameters.budget_pcts: expected [5, 10, 25], got {parameters.budget_pcts}")
    if parameters.tiles != 4:
        raise ConfigError(f"parameters.tiles: expected 4, got {parameters.tiles}")
    if parameters.k_values != (1, 5, 10):
        raise ConfigError(f"parameters.k_values: expected [1, 5, 10], got {parameters.k_values}")
    for field in ("query_concurrency", "request_concurrency"):
        value = getattr(parameters, field)
        if value <= 0:
            raise ConfigError(f"parameters.{field}: expected positive integer, got {value}")
    if parameters.timeout_seconds <= 0:
        raise ConfigError(f"parameters.timeout_seconds: expected positive value, got {parameters.timeout_seconds}")


def _validate_parameters(config: Any) -> None:
    parameters = config.parameters
    if config.preset == "zoomeye.manifest":
        validate_positive_integer("parameters.subset_size", parameters["subset_size"])
        seed = parameters["selection_seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ConfigError(f"parameters.selection_seed: expected non-negative integer, got {seed}")
    validate_positive_integer("parameters.query_limit", parameters.get("query_limit"), nullable=True)
    if config.preset == "vas.paper_fullgrid" and parameters["reward"] not in {"target", "similarity"}:
        raise ConfigError(f"parameters.reward: expected target or similarity, got {parameters['reward']!r}")
    if config.preset == "vas.paper_fullgrid":
        for field in ("epochs", "baseline_epochs"):
            validate_positive_integer(f"parameters.{field}", parameters[field])
    if config.preset in {"mechanisms.paper", "mechanisms.admissibility"}:
        validate_positive_integer("parameters.epochs", parameters["epochs"])
    if config.preset == "mechanisms.paper":
        validate_positive_integer("parameters.levelsync_topk", parameters["levelsync_topk"])
    if config.preset.startswith("rl_pointer."):
        PointerRecipe.from_parameters(parameters)
        for field in ("bc_epochs", "head_epochs"):
            validate_positive_integer(f"parameters.{field}", parameters[field])
        cells = tuple(str(value) for value in parameters["cells"])
        expected = {f"s{int(seed)}f{fold}" for seed in parameters["seeds"] for fold in range(int(parameters["k"]))}
        if not cells or len(cells) != len(set(cells)) or not set(cells) <= expected:
            raise ConfigError(f"parameters.cells: expected unique configured seed-fold cells, got {cells}")


def validate_compare_config(config: Any) -> None:
    """Validate selected preset identity, complete parameters, and timing support."""
    if config.preset not in COMPARISON_PRESETS:
        raise ConfigError(f"preset: expected registered preset, got {config.preset}")
    if not isinstance(config.parameters, Mapping):
        raise ConfigError(f"parameters: expected mapping, got {type(config.parameters).__name__}")
    actual, required = set(config.parameters), COMPARISON_PRESETS[config.preset].required
    if actual != required:
        raise ConfigError(f"parameters: expected keys {sorted(required)}, got {sorted(actual)}")
    _validate_parameters(config)
    if config.preset in _ZOOMEYE_PRESET_ENGINES:
        _validate_zoomeye(config)
    if config.timed and not COMPARISON_PRESETS[config.preset].timed:
        raise ConfigError(f"timed: expected false for {config.preset}, got true")


def _runtime_values(raw: dict[str, Any]) -> dict[str, Any]:
    preset = str(raw.get("preset", ""))
    result = dict(raw)
    parameters = dict(result.get("parameters", {}))
    metadata = COMPARISON_PRESETS.get(preset)
    if metadata is not None:
        for key, value in metadata.defaults.items():
            parameters.setdefault(key, value)
    result["parameters"] = parameters
    if preset not in _ZOOMEYE_PRESET_ENGINES:
        return result
    for key in _DERIVED_ZOOMEYE_KEYS:
        if key in parameters:
            raise ConfigError(f"parameters.{key}: expected absent (derived from preset), got {parameters[key]!r}")
    engine = _ZOOMEYE_PRESET_ENGINES.get(preset)
    if engine is not None:
        parameters.update(
            {
                "engine": engine,
                "model_revision": ZOOMEYE_ENGINES[engine],
                "kind": "zoomeye",
                "tiles": 4,
            }
        )
    parameters["api_key"] = os.environ.get("VLLM_API_KEY", "EMPTY")
    result["parameters"] = parameters
    return result


def load_compare_config(path: str | Path) -> CompareConfig:
    """Load and validate one comparison experiment."""
    config = load_typed_config(
        path,
        CompareConfig,
        defaults={"timed": False},
        transform=_runtime_values,
    )
    validate_compare_config(config)
    return config


__all__ = [
    "LLAVA_MODEL",
    "LLAVA_REVISION",
    "QWEN3_MODEL",
    "QWEN3_REVISION",
    "ZOOMEYE_ENGINES",
    "CompareConfig",
    "ZoomEyeParameters",
    "load_compare_config",
    "validate_compare_config",
]

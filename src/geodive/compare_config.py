"""Resolve and validate comparison-specific configuration schemas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


LLAVA_MODEL = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
LLAVA_REVISION = "0d50680527681998e456c7b78950205bedd8a068"
QWEN3_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
ZOOMEYE_ENGINES = {
    LLAVA_MODEL: LLAVA_REVISION,
    QWEN3_MODEL: QWEN3_REVISION,
}


def _error(message: str) -> ValueError:
    from geodive.config import ConfigError

    return ConfigError(message)


@dataclass(frozen=True)
class MechanismParameters:
    """Configure the mechanism comparison placeholder."""

    widths: tuple[int, ...]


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


CompareParameters = MechanismParameters | ZoomEyeParameters


def resolve_compare_preset(raw: dict[str, Any]) -> dict[str, Any]:
    """Expand the selected comparison preset while retaining common fields."""
    if raw.get("stage") != "compare" or "presets" not in raw:
        return raw
    presets = raw.get("presets")
    name = raw.get("preset")
    if not isinstance(presets, dict):
        raise _error(f"presets: expected mapping, got {type(presets).__name__}")
    if name not in presets:
        raise _error(f"preset: expected a key in presets, got {name!r}")
    selected = presets[name]
    if not isinstance(selected, dict):
        raise _error(f"presets.{name}: expected mapping, got {type(selected).__name__}")
    merged = {key: value for key, value in raw.items() if key != "presets"}
    merged.update(selected)
    return merged


def _validate_zoomeye(config: Any, parameters: ZoomEyeParameters) -> None:
    if config.arm_spec != "zoomeye":
        raise _error(f"arm_spec: expected zoomeye, got {config.arm_spec!r}")
    if parameters.kind != "zoomeye":
        raise _error(f"parameters.kind: expected zoomeye, got {parameters.kind!r}")
    revision = ZOOMEYE_ENGINES.get(parameters.engine)
    if revision is None:
        raise _error(f"parameters.engine: expected maintained ZoomEye engine, got {parameters.engine!r}")
    if parameters.model_revision != revision:
        raise _error(f"parameters.model_revision: expected {revision}, got {parameters.model_revision}")
    if len(parameters.query_indices) != len(set(parameters.query_indices)):
        raise _error("parameters.query_indices: expected unique values, got duplicates")
    if not parameters.query_indices:
        raise _error("parameters.query_indices: expected non-empty explicit cohort, got empty")
    if any(index < 0 for index in parameters.query_indices):
        raise _error(f"parameters.query_indices: expected non-negative values, got {parameters.query_indices}")
    if parameters.budget_pcts != (5.0, 10.0, 25.0):
        raise _error(f"parameters.budget_pcts: expected [5, 10, 25], got {parameters.budget_pcts}")
    for field in ("query_concurrency", "request_concurrency"):
        value = getattr(parameters, field)
        if value <= 0:
            raise _error(f"parameters.{field}: expected positive integer, got {value}")
    if parameters.timeout_seconds <= 0:
        raise _error(f"parameters.timeout_seconds: expected positive value, got {parameters.timeout_seconds}")


def validate_compare_config(config: Any) -> None:
    """Validate the schema selected by a comparison preset."""
    parameters = config.parameters
    if isinstance(parameters, ZoomEyeParameters):
        _validate_zoomeye(config, parameters)
    elif not isinstance(parameters, MechanismParameters):
        raise _error(f"parameters: expected maintained comparison schema, got {type(parameters).__name__}")


__all__ = [
    "CompareParameters",
    "LLAVA_MODEL",
    "LLAVA_REVISION",
    "MechanismParameters",
    "QWEN3_MODEL",
    "QWEN3_REVISION",
    "ZOOMEYE_ENGINES",
    "ZoomEyeParameters",
    "resolve_compare_preset",
    "validate_compare_config",
]

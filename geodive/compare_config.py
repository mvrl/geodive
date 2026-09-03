"""Define and load typed comparison configurations."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from geodive.config import ScriptConfig, load_typed_config


LLAVA_MODEL = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
LLAVA_REVISION = "0d50680527681998e456c7b78950205bedd8a068"
QWEN3_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
QWEN3_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
ZOOMEYE_ENGINES = {
    LLAVA_MODEL: LLAVA_REVISION,
    QWEN3_MODEL: QWEN3_REVISION,
}

_REQUIRED = {
    "baselines.paper": {"cache", "seeds", "k", "val_frac", "draw_seed", "budget_pcts", "depth_levels", "k_values"},
    "tdm.paper": {"cache", "head_bundle", "seeds", "k", "val_frac", "budget_pcts", "k_values", "n_boot", "epochs", "learning_rate", "batch_pairs", "max_descendants", "query_limit"},
    "mechanisms.paper": {"cache", "head_bundle", "seeds", "k", "val_frac", "budget_pcts", "k_values", "beam_widths", "attention_temperature", "attention_level", "levelsync_topk", "zoom_thresholds", "zoom_depth_biases", "zoom_max_branches", "epochs", "query_limit"},
    "mechanisms.admissibility": {"cache", "head_bundle", "seeds", "k", "val_frac", "query_limit"},
    "otm.image_fullgrid": {"cache", "baseline_head_bundle", "seeds", "k", "val_frac", "rounds", "budget_fracs", "k_values", "epochs", "onpolicy_epochs", "quantile", "learning_rate", "batch_pairs", "max_descendants", "query_batch", "query_limit"},
    "otm.image_sizeaware_control": {"cache", "baseline_head_bundle", "seeds", "k", "val_frac", "rounds", "budget_fracs", "k_values", "epochs", "onpolicy_epochs", "quantile", "learning_rate", "batch_pairs", "max_descendants", "query_batch", "query_limit"},
    "otm.text_s74": {"cache", "baseline_head_bundle", "seeds", "k", "val_frac", "rounds", "budget_fracs", "k_values", "epochs", "onpolicy_epochs", "quantile", "learning_rate", "batch_pairs", "max_descendants", "query_batch", "query_limit"},
    "vas.paper_fullgrid": {"cache", "seeds", "k", "val_frac", "budget_fracs", "k_values", "epochs", "baseline_epochs", "reward", "learning_rate", "gamma", "key_dim", "hidden", "batch_queries", "query_batch", "train_horizon", "query_limit"},
    "rl_pointer.image_ninecell": {"cache", "head_bundle", "cells", "seeds", "k", "val_frac", "policy_val_frac", "head_epochs", "budget_pcts", "k_values", "hidden", "dropout", "bc_epochs", "patience", "batch_size", "microbatch_states", "learning_rate", "weight_decay", "use_tie_targets", "query_limit"},
    "rl_pointer.text_s74": {"cache", "head_bundle", "cells", "seeds", "k", "val_frac", "policy_val_frac", "head_epochs", "budget_pcts", "k_values", "hidden", "dropout", "bc_epochs", "patience", "batch_size", "microbatch_states", "learning_rate", "weight_decay", "use_tie_targets", "query_limit"},
    "cascade.paper": {"cache", "cheap_gallery", "cheap_queries", "shortlists", "cheap_flops", "backbone_flops", "seeds", "k", "val_frac", "k_values", "latency_ratio"},
    "systems.paper": {"cache", "records", "latency_measurement", "ann_query_seconds", "warmup", "repeats", "budgets", "query_limit"},
    "adapter_overlap.paper": {"canonical_records", "heldout_records", "heldout_pool", "arms", "budget_pcts", "k_values", "n_boot"},
    "synthetic_depth.paper": {"dim", "n_trees", "depths", "rho", "query_mix", "n_queries", "seeds", "calibration_seed_offset", "budget_pcts", "quantile"},
    "sampled_target_bias.paper": {"cache", "sampling_seed", "sensitivity_seeds", "k", "val_frac", "max_descendants"},
    "zoomeye.llava_caption_first_tiles4": {"api_key", "budget_pcts", "cache", "endpoint", "engine", "imagery", "k_values", "kind", "manifest", "model_revision", "query_concurrency", "query_indices", "request_concurrency", "tiles", "timeout_seconds"},
    "zoomeye.qwen3_caption_first_tiles4": {"api_key", "budget_pcts", "cache", "endpoint", "engine", "imagery", "k_values", "kind", "manifest", "model_revision", "query_concurrency", "query_indices", "request_concurrency", "tiles", "timeout_seconds"},
}

_OTM_IMAGE_DEFAULTS = {
    "baseline_head_bundle": "", "batch_pairs": 2048, "cache": "results:caches/image",
    "epochs": 400, "k": 3, "k_values": [1, 10], "learning_rate": 0.001,
    "max_descendants": 24, "onpolicy_epochs": 150, "quantile": 0.99,
    "query_batch": 128, "query_limit": None, "rounds": 3, "seeds": [0, 1, 2],
    "val_frac": 0.2,
}
_ZOOMEYE_DEFAULTS = {
    "budget_pcts": [5.0, 10.0, 25.0], "cache": "results:caches/image",
    "endpoint": "http://127.0.0.1:8000", "imagery": "data:dense20k/imagery",
    "k_values": [1, 5, 10], "kind": "zoomeye",
    "manifest": "data:references/zoomeye/zoomeye_500_manifest.jsonl",
    "query_concurrency": 10, "query_indices": list(range(50)),
    "request_concurrency": 2, "tiles": 4, "timeout_seconds": 180.0,
}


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


def _error(message: str) -> ValueError:
    from geodive.config import ConfigError

    return ConfigError(message)


def _validate_zoomeye(config: Any) -> None:
    values = config.parameters
    parameters = ZoomEyeParameters(
        kind=str(values["kind"]), engine=str(values["engine"]),
        model_revision=str(values["model_revision"]), endpoint=str(values["endpoint"]),
        api_key=str(values["api_key"]), manifest=str(values["manifest"]),
        cache=str(values["cache"]), imagery=str(values["imagery"]),
        query_indices=tuple(int(value) for value in values["query_indices"]),
        budget_pcts=tuple(float(value) for value in values["budget_pcts"]),
        query_concurrency=int(values["query_concurrency"]),
        request_concurrency=int(values["request_concurrency"]),
        timeout_seconds=float(values["timeout_seconds"]), tiles=int(values["tiles"]),
        k_values=tuple(int(value) for value in values["k_values"]),
    )
    if parameters.kind != "zoomeye":
        raise _error(f"parameters.kind: expected zoomeye, got {parameters.kind!r}")
    revision = ZOOMEYE_ENGINES.get(parameters.engine)
    if revision is None:
        raise _error(f"parameters.engine: expected registered ZoomEye engine, got {parameters.engine!r}")
    if parameters.model_revision != revision:
        raise _error(f"parameters.model_revision: expected {revision}, got {parameters.model_revision}")
    if not parameters.query_indices or len(parameters.query_indices) != len(set(parameters.query_indices)):
        raise _error(f"parameters.query_indices: expected unique non-empty values, got {parameters.query_indices}")
    if any(index < 0 for index in parameters.query_indices):
        raise _error(f"parameters.query_indices: expected non-negative values, got {parameters.query_indices}")
    if parameters.budget_pcts != (5.0, 10.0, 25.0):
        raise _error(f"parameters.budget_pcts: expected [5, 10, 25], got {parameters.budget_pcts}")
    if parameters.tiles != 4:
        raise _error(f"parameters.tiles: expected 4, got {parameters.tiles}")
    if parameters.k_values != (1, 5, 10):
        raise _error(f"parameters.k_values: expected [1, 5, 10], got {parameters.k_values}")
    for field in ("query_concurrency", "request_concurrency"):
        value = getattr(parameters, field)
        if value <= 0:
            raise _error(f"parameters.{field}: expected positive integer, got {value}")
    if parameters.timeout_seconds <= 0:
        raise _error(f"parameters.timeout_seconds: expected positive value, got {parameters.timeout_seconds}")


def validate_compare_config(config: Any) -> None:
    """Validate selected preset identity, complete parameters, and timing support."""
    if config.preset not in _REQUIRED:
        raise _error(f"preset: expected registered preset, got {config.preset}")
    if not isinstance(config.parameters, Mapping):
        raise _error(f"parameters: expected mapping, got {type(config.parameters).__name__}")
    actual, required = set(config.parameters), _REQUIRED[config.preset]
    if actual != required:
        raise _error(f"parameters: expected keys {sorted(required)}, got {sorted(actual)}")
    if config.preset.startswith("zoomeye."):
        _validate_zoomeye(config)
    timed_presets = {"otm.image_fullgrid", "otm.image_sizeaware_control", "vas.paper_fullgrid"}
    if config.timed and config.preset not in timed_presets:
        raise _error(f"timed: expected false for {config.preset}, got true")


def _runtime_values(raw: dict[str, Any]) -> dict[str, Any]:
    result = dict(raw)
    preset = str(result.get("preset", ""))
    parameters = {}
    if preset in {"otm.image_fullgrid", "otm.image_sizeaware_control"}:
        parameters.update(_OTM_IMAGE_DEFAULTS)
    if preset.startswith("zoomeye."):
        parameters.update(_ZOOMEYE_DEFAULTS)
    parameters.update(result.get("parameters", {}))
    if preset.startswith("zoomeye."):
        parameters["api_key"] = os.environ.get("VLLM_API_KEY", "EMPTY")
    result["parameters"] = parameters
    return result


def load_compare_config(path: str | Path) -> CompareConfig:
    """Load and validate one comparison experiment."""
    config = load_typed_config(
        path, CompareConfig, defaults={"timed": False}, transform=_runtime_values,
    )
    validate_compare_config(config)
    return config


__all__ = [
    "LLAVA_MODEL", "LLAVA_REVISION", "QWEN3_MODEL", "QWEN3_REVISION",
    "ZOOMEYE_ENGINES", "CompareConfig", "ZoomEyeParameters",
    "load_compare_config", "validate_compare_config",
]

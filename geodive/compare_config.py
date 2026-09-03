"""Define and load typed comparison configurations."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from geodive.config import ConfigError, ScriptConfig, load_typed_config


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
    "rl_pointer.image_ninecell": {"cache", "head_bundle", "cells", "seeds", "k", "val_frac", "policy_val_frac", "head_epochs", "k_values", "hidden", "dropout", "bc_epochs", "patience", "batch_size", "microbatch_states", "learning_rate", "weight_decay", "use_tie_targets", "query_limit"},
    "rl_pointer.text_s74": {"cache", "head_bundle", "cells", "seeds", "k", "val_frac", "policy_val_frac", "head_epochs", "k_values", "hidden", "dropout", "bc_epochs", "patience", "batch_size", "microbatch_states", "learning_rate", "weight_decay", "use_tie_targets", "query_limit"},
    "cascade.paper": {"cache", "cheap_gallery", "cheap_queries", "shortlists", "cheap_flops", "backbone_flops", "seeds", "k", "val_frac", "k_values", "latency_ratio"},
    "systems.paper": {"cache", "records", "latency_measurement", "ann_query_seconds", "warmup", "repeats", "budgets", "query_limit"},
    "adapter_overlap.paper": {"canonical_records", "heldout_records", "heldout_pool", "arms", "budget_pcts", "k_values", "n_boot"},
    "synthetic_depth.paper": {"dim", "n_trees", "depths", "rho", "query_mix", "n_queries", "seeds", "calibration_seed_offset", "budget_pcts", "quantile"},
    "sampled_target_bias.paper": {"cache", "sampling_seed", "sensitivity_seeds", "k", "val_frac", "max_descendants"},
    "zoomeye.llava_caption_first_tiles4": {"api_key", "budget_pcts", "cache", "endpoint", "engine", "imagery", "k_values", "kind", "manifest", "model_revision", "query_concurrency", "query_indices", "request_concurrency", "tiles", "timeout_seconds"},
    "zoomeye.qwen3_caption_first_tiles4": {"api_key", "budget_pcts", "cache", "endpoint", "engine", "imagery", "k_values", "kind", "manifest", "model_revision", "query_concurrency", "query_indices", "request_concurrency", "tiles", "timeout_seconds"},
}

_ARM_NAMES = {
    "baselines.paper": "baselines", "tdm.paper": "tdm",
    "mechanisms.paper": "mechanisms", "mechanisms.admissibility": "mechanisms",
    "otm.image_fullgrid": "otm", "otm.image_sizeaware_control": "otm", "otm.text_s74": "otm",
    "vas.paper_fullgrid": "vas", "rl_pointer.image_ninecell": "rl_pointer",
    "rl_pointer.text_s74": "rl_pointer", "cascade.paper": "cascade",
    "systems.paper": "systems", "adapter_overlap.paper": "adapter_overlap",
    "synthetic_depth.paper": "synthetic_depth", "sampled_target_bias.paper": "sampled_target_bias",
    "zoomeye.llava_caption_first_tiles4": "zoomeye",
    "zoomeye.qwen3_caption_first_tiles4": "zoomeye",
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

    arm_spec: str
    preset: str
    timed: bool
    parameters: Mapping[str, Any]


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
    limit = parameters.get("query_limit")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0):
        raise ConfigError(f"parameters.query_limit: expected positive integer or null, got {limit}")
    if config.preset == "vas.paper_fullgrid" and parameters["reward"] not in {"target", "similarity"}:
        raise ConfigError(
            f"parameters.reward: expected target or similarity, got {parameters['reward']!r}"
        )
    if config.preset == "vas.paper_fullgrid":
        for field in ("epochs", "baseline_epochs"):
            value = parameters[field]
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigError(f"parameters.{field}: expected positive integer, got {value}")
    if config.preset == "mechanisms.paper":
        width = parameters["levelsync_topk"]
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            raise ConfigError(f"parameters.levelsync_topk: expected positive integer, got {width}")
    if config.preset.startswith("rl_pointer."):
        for field in ("bc_epochs", "head_epochs"):
            value = parameters[field]
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigError(f"parameters.{field}: expected positive integer, got {value}")
        cells = tuple(str(value) for value in parameters["cells"])
        expected = {
            f"s{int(seed)}f{fold}"
            for seed in parameters["seeds"] for fold in range(int(parameters["k"]))
        }
        if not cells or len(cells) != len(set(cells)) or not set(cells) <= expected:
            raise ConfigError(
                f"parameters.cells: expected unique configured seed-fold cells, got {cells}"
            )


def validate_compare_config(config: Any) -> None:
    """Validate selected preset identity, complete parameters, and timing support."""
    if config.preset not in _REQUIRED:
        raise ConfigError(f"preset: expected registered preset, got {config.preset}")
    expected_arm = _ARM_NAMES[config.preset]
    if config.arm_spec != expected_arm:
        raise ConfigError(f"arm_spec: expected {expected_arm}, got {config.arm_spec}")
    if not isinstance(config.parameters, Mapping):
        raise ConfigError(f"parameters: expected mapping, got {type(config.parameters).__name__}")
    actual, required = set(config.parameters), _REQUIRED[config.preset]
    if actual != required:
        raise ConfigError(f"parameters: expected keys {sorted(required)}, got {sorted(actual)}")
    _validate_parameters(config)
    if config.preset.startswith("zoomeye."):
        _validate_zoomeye(config)
    if config.timed and config.arm_spec not in {"otm", "vas"}:
        raise ConfigError(f"timed: expected false for {config.arm_spec}, got true")


def _runtime_values(raw: dict[str, Any]) -> dict[str, Any]:
    if not str(raw.get("preset", "")).startswith("zoomeye."):
        return raw
    result = dict(raw)
    parameters = dict(result.get("parameters", {}))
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

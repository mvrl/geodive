"""Load and validate typed stage configurations."""

from __future__ import annotations

import dataclasses
import os
import re
import types
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, get_args, get_origin, get_type_hints

import yaml

from geodive.compare_config import resolve_compare_preset, validate_compare_config
from geodive.descent_config import DescentFitOptions, resolve_descent_preset, validate_descent_config
from geodive.rerank_config import resolve_rerank_preset, validate_rerank_config
from geodive.train_config import (
    DatasetRefs,
    CaptionOptions,
    LoraOptions,
    ModelOptions,
    BoundLossOptions,
    LossOptions,
    CropOptions,
    InstanceOptions,
    OptimizerOptions,
    TrainerOptions,
)

_ENV_PATTERN = re.compile(r"\$\{([^}:]+)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """Report a local configuration contract violation."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Load YAML while rejecting duplicate mapping keys."""


def _construct_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConfigError(f"config key: expected unique key, got {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


@dataclass(frozen=True)
class RunConfig:
    """Identify one resolved stage run."""

    id: str
    seed: int
    device: str
    workers: int


@dataclass(frozen=True)
class PathsConfig:
    """Hold deployment roots derived from the data root."""

    data_root: Path
    checkpoint_root: Path
    results_root: Path


@dataclass(frozen=True)
class FoldOptions:
    """Configure site-blocked folds."""

    k: int
    seeds: tuple[int, ...]
    val_frac: float
    strict_nodes: bool


@dataclass(frozen=True)
class BatchOptions:
    """Configure batch execution."""

    size: int
    workers: int


@dataclass(frozen=True)
class FitLossOptions:
    """Configure a fitted head loss."""

    kind: str
    quantile: float


@dataclass(frozen=True)
class SampleSizeOptions:
    """Configure fit sample counts."""

    positives: int
    descendants: int


@dataclass(frozen=True)
class RenderTolerances:
    """Configure figure comparison tolerances."""

    pixel_fraction: float
    value_absolute: float


@dataclass(frozen=True)
class VerifyTolerances:
    """Configure verification tolerances."""

    floating_absolute: float
    layout_fraction: float


@dataclass(frozen=True)
class ReportCostOptions:
    """Configure report-only cost conversions."""

    forward_ms_per_tile: float
    gflops_per_tile: float
    cascade_latency_ratio: float
    cascade_flops_ratio: float
    cascade_shortlist: int


@dataclass(frozen=True, kw_only=True)
class StageConfig:
    """Provide the common stage configuration header."""

    schema_version: int
    stage: str
    run: RunConfig
    paths: PathsConfig
    output: str


@dataclass(frozen=True, kw_only=True)
class DataConfig(StageConfig):
    """Validate data preparation settings."""

    mode: str
    datasets: DatasetRefs
    captions: CaptionOptions


@dataclass(frozen=True, kw_only=True)
class TrainConfig(StageConfig):
    """Validate image or text training settings."""

    task: str
    profile: str
    model: ModelOptions
    loss: LossOptions
    data: CropOptions
    instances: InstanceOptions
    optimizer: OptimizerOptions
    trainer: TrainerOptions


@dataclass(frozen=True, kw_only=True)
class ExportCheckpointConfig(StageConfig):
    """Validate checkpoint export settings."""

    input: str
    source_key_mapping: Mapping[str, str]
    adapter_names: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class CacheConfig(StageConfig):
    """Validate cache construction settings."""

    mode: str
    encoder: str
    dataset: str
    crop: CropOptions
    ordering: str
    batch: BatchOptions
    source_cache: str


@dataclass(frozen=True, kw_only=True)
class FitConfig(StageConfig):
    """Validate bound-head fitting settings."""

    head_spec: str
    folds: FoldOptions
    loss: FitLossOptions
    sample_sizes: SampleSizeOptions
    optimizer: OptimizerOptions
    cache: str
    epochs: int


@dataclass(frozen=True, kw_only=True)
class DescentConfig(StageConfig):
    """Validate fixed or adaptive descent settings."""

    preset: str
    mode: str
    arms: tuple[str, ...]
    budget_pcts: tuple[float, ...]
    tau_grid: tuple[float, ...]
    tau_source: str
    stop_k: int
    target_reach: float
    cap_frac: float
    k_values: tuple[int, ...]
    n_boot: int
    baseline_arm: str
    folds: FoldOptions
    fit: DescentFitOptions
    cache: str
    head_bundle: str
    record_mode: str


@dataclass(frozen=True, kw_only=True)
class RerankConfig(StageConfig):
    """Validate plain or MaxSim reranking settings."""

    preset: str
    candidate_universes: tuple[str, ...]
    arms: tuple[str, ...]
    shortlist: int
    budget_pcts: tuple[float, ...]
    records: str
    adaptive_records: str
    cache: str
    patch_cache: str
    k_values: tuple[int, ...]
    n_boot: int
    query_batch: int
    gallery_batch: int
    candidate_batch: int
    allow_tf32: bool
    reference_root: str


@dataclass(frozen=True, kw_only=True)
class CompareConfig(StageConfig):
    """Validate a registered comparison preset."""

    arm_spec: str
    preset: str
    timed: bool
    parameters: Mapping[str, Any]


@dataclass(frozen=True, kw_only=True)
class QualitativeConfig(StageConfig):
    """Validate case mining or export settings."""

    mode: str
    case_ids: tuple[int, ...]
    caps: tuple[int, ...]
    imagery_root: str
    head_bundle: str


@dataclass(frozen=True, kw_only=True)
class ReportConfig(StageConfig):
    """Validate report assembly settings."""

    profile: str
    bundle_inputs: Mapping[str, str]
    emitters: tuple[str, ...]
    inline_ledgers: tuple[str, ...]
    reference_tables: str
    manifest: str
    provenance: str
    publish_policy: str
    costs: ReportCostOptions


@dataclass(frozen=True, kw_only=True)
class FigureConfig(StageConfig):
    """Validate figure rendering settings."""

    asset_ids: tuple[str, ...]
    input_manifest: str
    static_root: str
    render_tolerances: RenderTolerances


@dataclass(frozen=True, kw_only=True)
class VerifyConfig(StageConfig):
    """Validate a verification profile."""

    profile: str
    report_config: str
    references: Mapping[str, str]
    tolerances: VerifyTolerances
    required_checks: tuple[str, ...]


VERIFY_CHECKS = (
    "identities", "checkpoint", "cache", "determinism", "traversal", "records",
    "full_budget_closure", "endpoints", "rerank", "cells", "tables", "figures",
    "camera_ready_flags", "repository",
)


from geodive.figure_config import FigureConfig as FigureStageConfig
from geodive.qualitative_config import QualitativeConfig as QualitativeStageConfig


CONFIG_TYPES: dict[str, type[StageConfig]] = {
    "data": DataConfig,
    "train": TrainConfig,
    "export-checkpoint": ExportCheckpointConfig,
    "cache": CacheConfig,
    "fit": FitConfig,
    "descent": DescentConfig,
    "rerank": RerankConfig,
    "compare": CompareConfig,
    "qualitative": QualitativeStageConfig,
    "report": ReportConfig,
    "figures": FigureStageConfig,
    "verify": VerifyConfig,
}


COMPARE_PRESETS = {
    "baselines.paper", "mechanisms.admissibility",
    "tdm.paper", "otm.image_fullgrid", "otm.image_sizeaware_control", "otm.text_s74",
    "vas.paper_fullgrid", "rl_pointer.image_ninecell", "rl_pointer.text_s74",
    "mechanisms.paper", "cascade.paper", "systems.paper",
    "zoomeye.llava_caption_first_tiles4", "zoomeye.qwen3_caption_first_tiles4",
    "synthetic_depth.paper", "adapter_overlap.paper", "sampled_target_bias.paper",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"config: expected readable YAML, got {path}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"config: expected mapping, got {type(value).__name__}")
    return value


def _expand_string(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        found = os.environ.get(name)
        if found is not None:
            return found
        if default is not None:
            return default
        raise ConfigError(f"environment.{name}: expected set variable, got unresolved")

    return _ENV_PATTERN.sub(replace, value)


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, str):
        return _expand_string(value)
    return value


def _derive_paths(raw: dict[str, Any]) -> dict[str, Any]:
    paths = raw.get("paths")
    if not isinstance(paths, dict):
        raise ConfigError(f"paths: expected mapping, got {type(paths).__name__}")
    data_root = str(paths.get("data_root", "")).strip()
    if not data_root:
        raise ConfigError("paths.data_root: expected non-empty path, got empty")
    result = dict(raw)
    resolved = dict(paths)
    resolved["data_root"] = data_root
    resolved["checkpoint_root"] = paths.get("checkpoint_root") or str(Path(data_root) / "checkpoints")
    resolved["results_root"] = paths.get("results_root") or str(Path(data_root) / "results")
    result["paths"] = resolved
    output = result.get("output")
    if isinstance(output, str) and output and not Path(output).is_absolute():
        result["output"] = str(Path(resolved["results_root"]) / output)
    return _resolve_root_paths(result, resolved)


def _resolve_root_paths(value: Any, roots: Mapping[str, str]) -> Any:
    """Resolve explicit root-qualified strings anywhere in a configuration."""
    if isinstance(value, dict):
        return {key: _resolve_root_paths(item, roots) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_root_paths(item, roots) for item in value]
    if not isinstance(value, str):
        return value
    prefixes = {
        "data:": roots["data_root"],
        "results:": roots["results_root"],
        "checkpoint:": roots["checkpoint_root"],
    }
    for prefix, root in prefixes.items():
        if value.startswith(prefix):
            relative = value.removeprefix(prefix)
            if not relative or Path(relative).is_absolute():
                raise ConfigError(f"path: expected relative value after {prefix}, got {relative!r}")
            return str(Path(root) / relative)
    return value


def _is_instance(value: Any, expected: type) -> bool:
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, expected)


def _coerce_collection(value: Any, annotation: Any, field_name: str) -> Any:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (tuple, list):
        if not isinstance(value, list):
            raise ConfigError(f"{field_name}: expected list, got {type(value).__name__}")
        items = [_coerce(item, args[0], f"{field_name}[]") for item in value]
        return tuple(items) if origin is tuple else items
    if origin in (dict, Mapping, MappingABC):
        if not isinstance(value, dict):
            raise ConfigError(f"{field_name}: expected mapping, got {type(value).__name__}")
        key_type, value_type = args
        return {
            _coerce(key, key_type, f"{field_name}.key"): _coerce(item, value_type, f"{field_name}.{key}")
            for key, item in value.items()
        }
    return None


def _coerce(value: Any, annotation: Any, field_name: str) -> Any:
    if annotation is Any:
        return value
    if dataclasses.is_dataclass(annotation):
        return _build_dataclass(annotation, value, field_name)
    collection = _coerce_collection(value, annotation, field_name)
    if collection is not None:
        return collection
    origin = get_origin(annotation)
    if origin in (types.UnionType,):
        for option in get_args(annotation):
            try:
                return _coerce(value, option, field_name)
            except ConfigError:
                continue
    if annotation is Path and isinstance(value, str):
        return Path(value)
    if _is_instance(value, annotation):
        return float(value) if annotation is float else value
    expected = getattr(annotation, "__name__", str(annotation))
    raise ConfigError(f"{field_name}: expected {expected}, got {type(value).__name__}")


def _build_dataclass(cls: type, value: Any, field_name: str):
    if not isinstance(value, dict):
        raise ConfigError(f"{field_name}: expected mapping, got {type(value).__name__}")
    hints = get_type_hints(cls)
    names = {field.name for field in dataclasses.fields(cls)}
    unknown = sorted(set(value).difference(names))
    if unknown:
        raise ConfigError(f"{field_name}: expected known keys, got {unknown}")
    missing = sorted(name for name in names if name not in value)
    if missing:
        raise ConfigError(f"{field_name}: expected keys {missing}, got missing")
    kwargs = {
        name: _coerce(value[name], hints[name], f"{field_name}.{name}")
        for name in names
    }
    return cls(**kwargs)


def _validate_common(config: StageConfig, expected_stage: str) -> None:
    if config.schema_version != 1:
        raise ConfigError(f"schema_version: expected 1, got {config.schema_version}")
    if config.stage != expected_stage:
        raise ConfigError(f"stage: expected {expected_stage}, got {config.stage}")
    if not config.run.id:
        raise ConfigError("run.id: expected non-empty string, got empty")
    if config.run.workers < 0:
        raise ConfigError(f"run.workers: expected non-negative integer, got {config.run.workers}")
    if not config.output:
        raise ConfigError("output: expected non-empty path, got empty")


def _validate_report(config: ReportConfig) -> None:
    if config.profile not in {"submitted", "camera_ready"}:
        raise ConfigError(f"profile: expected submitted or camera_ready, got {config.profile}")
    if config.publish_policy not in {"replace", "validate"}:
        raise ConfigError(f"publish_policy: expected replace or validate, got {config.publish_policy}")
    costs = dataclasses.astuple(config.costs)
    if any(value <= 0 for value in costs):
        raise ConfigError(f"costs: expected positive values, got {list(costs)}")


def _validate_verify(config: VerifyConfig) -> None:
    if config.profile not in {"submitted", "camera_ready"}:
        raise ConfigError(f"profile: expected submitted or camera_ready, got {config.profile}")
    if config.required_checks != VERIFY_CHECKS:
        raise ConfigError(f"required_checks: expected {list(VERIFY_CHECKS)}, got {list(config.required_checks)}")


def _validate_semantics(config: StageConfig) -> None:
    if isinstance(config, TrainConfig) and config.profile not in {"paper", "smoke", "heldout_overlap"}:
        raise ConfigError(f"profile: expected paper, smoke, or heldout_overlap, got {config.profile}")
    if isinstance(config, CompareConfig) and config.preset not in COMPARE_PRESETS:
        raise ConfigError(f"preset: expected registered preset, got {config.preset}")
    if isinstance(config, CacheConfig) and config.mode not in {"image", "patch", "text", "subset"}:
        raise ConfigError(f"mode: expected image, patch, text, or subset, got {config.mode}")
    if isinstance(config, ExportCheckpointConfig):
        if len(config.adapter_names) != 1 or config.adapter_names[0] not in {"shared", "gallery", "query"}:
            raise ConfigError(
                f"adapter_names: expected one of shared, gallery, or query, got {list(config.adapter_names)!r}"
            )
    if isinstance(config, DescentConfig):
        validate_descent_config(config)
    if isinstance(config, RerankConfig):
        validate_rerank_config(config)
    if isinstance(config, CompareConfig):
        validate_compare_config(config)
    if isinstance(config, QualitativeConfig) and config.mode not in {"mine", "export"}:
        raise ConfigError(f"mode: expected mine or export, got {config.mode}")
    if isinstance(config, VerifyConfig):
        _validate_verify(config)
    if isinstance(config, ReportConfig):
        _validate_report(config)


def load_stage_config(path: str | Path, expected_stage: str, preset: str | None = None) -> StageConfig:
    """Load one strict YAML file and return its typed stage schema."""
    if expected_stage not in CONFIG_TYPES:
        raise ConfigError(f"stage: expected known stage, got {expected_stage}")
    from geodive.text_config import build_text_stage_config, resolve_text_preset
    raw = _load_yaml(Path(path))
    if preset is not None:
        raw["preset"] = preset
    raw = resolve_compare_preset(
        resolve_rerank_preset(resolve_descent_preset(resolve_text_preset(_expand_env(raw))))
    )
    raw = _derive_paths(raw)
    if raw.get("stage") != expected_stage:
        raise ConfigError(f"stage: expected {expected_stage}, got {raw.get('stage')}")
    config = build_text_stage_config(raw, expected_stage, _build_dataclass)
    config = config or _build_dataclass(CONFIG_TYPES[expected_stage], raw, "config")
    _validate_common(config, expected_stage)
    _validate_semantics(config)
    return config


def apply_overrides(config: StageConfig, overrides: Mapping[str, Any]) -> StageConfig:
    """Apply the three config-valued common overrides."""
    run_updates = {
        key: overrides[key]
        for key in ("seed", "device", "workers")
        if overrides.get(key) is not None
    }
    run = dataclasses.replace(config.run, **run_updates) if run_updates else config.run
    output = overrides.get("output") or config.output
    if overrides.get("output") and not Path(output).is_absolute():
        output = str(config.paths.results_root / output)
    updated = dataclasses.replace(config, run=run, output=output)
    _validate_common(updated, config.stage)
    return updated


def config_to_dict(config: StageConfig) -> dict[str, Any]:
    """Convert a typed config into a JSON-safe dictionary."""
    def plain(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [plain(item) for item in value]
        return value

    return plain(dataclasses.asdict(config))

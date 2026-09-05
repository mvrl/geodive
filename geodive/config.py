"""Build strict typed configurations for the plain scripts."""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Callable, Mapping as MappingABC
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml

from geodive.io import resolve_portable_path, roots


class ConfigError(ValueError):
    """Report a local configuration contract violation."""


def validate_positive_integer(field: str, value: Any, *, nullable: bool = False) -> None:
    """Reject non-positive integers and booleans, allowing null when requested."""
    if nullable and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        expected = "positive integer or null" if nullable else "positive integer"
        raise ConfigError(f"{field}: expected {expected}, got {value}")


class _UniqueKeyLoader(yaml.SafeLoader):
    """Load YAML while rejecting duplicate mapping keys."""


def _construct_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict:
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


@dataclass(frozen=True, kw_only=True)
class ScriptConfig:
    """Provide the small common header used by every script."""

    run_id: str
    run_seed: int
    device: str
    output: str


ConfigT = TypeVar("ConfigT", bound=ScriptConfig)
DEFAULT_HEADER = {"run_id": "geodive", "run_seed": 0, "device": "cpu"}


def load_mapping(path: str | Path) -> dict[str, Any]:
    """Load one YAML mapping with duplicate-key rejection."""
    source = Path(path)
    try:
        value = yaml.load(source.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"config: expected readable YAML, got {source}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"config: expected mapping, got {type(value).__name__}")
    return value


def _resolve_paths(value: Any) -> Any:
    resolved = roots()
    path_roots = {
        "data": resolved.data,
        "results": resolved.results,
        "checkpoint": resolved.checkpoints,
    }
    if isinstance(value, dict):
        return {key: _resolve_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_paths(item) for item in value]
    if isinstance(value, str) and value.partition(":")[0] in path_roots:
        return str(resolve_portable_path(value, path_roots))
    return value


def _merge(base: Mapping[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in updates.items():
        current = result.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            result[key] = _merge(current, value)
        else:
            result[key] = value
    return result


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
    if isinstance(value, bool) and (annotation is int or int in get_args(annotation)):
        raise ConfigError(f"{field_name}: expected int, got bool")
    if dataclasses.is_dataclass(annotation):
        return _build_dataclass(annotation, value, field_name)
    collection = _coerce_collection(value, annotation, field_name)
    if collection is not None:
        return collection
    if get_origin(annotation) in (types.UnionType, Union):
        for option in get_args(annotation):
            try:
                return _coerce(value, option, field_name)
            except ConfigError:
                continue
        raise ConfigError(f"{field_name}: expected {annotation}, got {type(value).__name__}")
    if annotation is Path and isinstance(value, str):
        return Path(value)
    if annotation is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if annotation is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, annotation):
        return value
    expected = getattr(annotation, "__name__", str(annotation))
    raise ConfigError(f"{field_name}: expected {expected}, got {type(value).__name__}")


def _build_dataclass(cls: type[ConfigT], value: Any, field_name: str) -> ConfigT:
    if not isinstance(value, dict):
        raise ConfigError(f"{field_name}: expected mapping, got {type(value).__name__}")
    hints = get_type_hints(cls)
    names = {field.name for field in dataclasses.fields(cls)}
    unknown = sorted(set(value).difference(names))
    if unknown:
        raise ConfigError(f"{field_name}: expected known keys, got {unknown}")
    missing = sorted(names.difference(value))
    if missing:
        raise ConfigError(f"{field_name}: expected keys {missing}, got missing")
    kwargs = {name: _coerce(value[name], hints[name], f"{field_name}.{name}") for name in names}
    return cls(**kwargs)


def load_typed_config(
    path: str | Path,
    config_type: type[ConfigT],
    *,
    defaults: Mapping[str, Any] | None = None,
    transform: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> ConfigT:
    """Load one YAML file into its script-specific dataclass."""
    raw = load_mapping(path)
    merged = _merge(_merge(DEFAULT_HEADER, dict(defaults or {})), raw)
    if transform is not None:
        merged = transform(merged)
    merged = _resolve_paths(merged)
    output = str(merged.get("output", ""))
    if output and not Path(output).is_absolute():
        merged["output"] = str(
            resolve_portable_path(
                f"results:{output}",
                {"results": roots().results},
            )
        )
    config = _build_dataclass(config_type, merged, "config")
    if not config.run_id:
        raise ConfigError("run_id: expected non-empty string, got empty")
    if not config.output:
        raise ConfigError("output: expected non-empty path, got empty")
    return config


def override_config(config: ConfigT, values: Mapping[str, Any]) -> ConfigT:
    """Apply supported command-line values to one typed configuration."""
    updates = {key: values[key] for key in ("run_seed", "device", "output") if values.get(key) is not None}
    seed = values.get("run_seed")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ConfigError(f"seed: expected non-negative integer, got {seed}")
        for field in ("seed", "sampling_seed", "subset_seed"):
            if hasattr(config, field):
                updates[field] = seed
    output = updates.get("output")
    if output == "":
        raise ConfigError("output: expected non-empty path, got ''")
    if output and not Path(output).is_absolute():
        updates["output"] = str(
            resolve_portable_path(
                f"results:{output}",
                {"results": roots().results},
            )
        )
    return dataclasses.replace(config, **updates)


def config_to_dict(config: ScriptConfig) -> dict[str, Any]:
    """Convert a typed configuration into a JSON-safe dictionary."""

    def plain(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [plain(item) for item in value]
        return value

    return plain(dataclasses.asdict(config))

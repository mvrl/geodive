"""Load source checkpoints and export slim checkpoints with merged adapters."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from geodive.adapter.lora import validate_lora_config
from geodive.io import ArtifactInfo, atomic_write, load_torch_artifact

SOURCE_STATE_KEY_MAP = {
    "model.vision_encoder.vision_encoder.": "backbone.",
    "model.vision_encoder.projection.": "projection.",
}
_VISION_KEYS = {"model_name", "model_type", "input_channels", "lora"}


@dataclass(frozen=True)
class CheckpointSpec:
    """Describe the inference-relevant checkpoint constructor inputs."""

    model_name: str
    model_type: str
    input_channels: int
    embed_dim: int
    query_encoder: str
    adapter_names: tuple[str, ...]
    lora: dict[str, Any] | None
    bound_head: dict[str, Any] | None

    @classmethod
    def from_hparams(cls, hparams: Mapping[str, Any]) -> "CheckpointSpec":
        """Normalize checkpoint hyperparameters into the runtime contract."""
        if not isinstance(hparams, Mapping):
            raise ValueError(f"hyper_parameters: expected mapping, got {type(hparams).__name__}")
        vision = hparams.get("vision_config")
        if not isinstance(vision, Mapping):
            raise ValueError(f"vision_config: expected mapping, got {type(vision).__name__}")
        model_name = vision.get("model_name")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError(f"vision_config.model_name: expected non-empty string, got {model_name!r}")
        model_type = str(vision.get("model_type", "dinov3"))
        if model_type != "dinov3":
            raise ValueError(f"vision_config.model_type: expected dinov3, got {model_type!r}")
        channels = int(vision.get("input_channels", 3))
        if channels != 3:
            raise ValueError(f"vision_config.input_channels: expected 3, got {channels}")
        if bool(hparams.get("use_dual_encoder", False)):
            raise ValueError("use_dual_encoder: expected false, got true")
        embed_dim = int(hparams.get("embed_dim", vision.get("embed_dim", 0)))
        if embed_dim <= 0:
            raise ValueError(f"embed_dim: expected positive integer, got {embed_dim}")
        query_encoder = str(hparams.get("query_encoder", "shared"))
        names = cls._adapter_names(hparams, query_encoder)
        bound_head = hparams.get("bound_head")
        if bound_head is not None and not isinstance(bound_head, Mapping):
            raise ValueError(f"bound_head: expected mapping or null, got {type(bound_head).__name__}")
        if isinstance(bound_head, Mapping):
            hidden = int(bound_head.get("hidden", 256))
            feature = str(bound_head.get("feature", "logn"))
            if hidden <= 0:
                raise ValueError(f"bound_head.hidden: expected positive integer, got {hidden}")
            if feature != "logn":
                raise ValueError(f"bound_head.feature: expected logn, got {feature!r}")
        return cls(
            model_name,
            model_type,
            channels,
            embed_dim,
            query_encoder,
            names,
            validate_lora_config(vision.get("lora")),
            None if bound_head is None else dict(bound_head),
        )

    @staticmethod
    def _adapter_names(hparams: Mapping[str, Any], query_encoder: str) -> tuple[str, ...]:
        if query_encoder not in {"shared", "separate"}:
            raise ValueError(f"query_encoder: expected shared or separate, got {query_encoder!r}")
        raw_names = hparams.get("adapter_names")
        if query_encoder == "shared" and raw_names is None:
            return ("shared",)
        if not isinstance(raw_names, (list, tuple)) or not all(isinstance(name, str) for name in raw_names):
            raise ValueError(f"adapter_names: expected role metadata, got {raw_names!r}")
        names = tuple(raw_names)
        expected = {"gallery", "query"} if query_encoder == "separate" else {"shared"}
        if set(names) != expected or len(names) != len(expected):
            raise ValueError(f"adapter_names: expected {sorted(expected)!r}, got {list(names)!r}")
        return ("gallery", "query") if query_encoder == "separate" else ("shared",)


def load_checkpoint_payload(path: str | Path) -> dict[str, Any]:
    """Load one trusted Torch checkpoint on CPU."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"checkpoint: expected file, got {source}")
    payload = load_torch_artifact(source)
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint: expected mapping, got {type(payload).__name__}")
    if not isinstance(payload.get("state_dict"), Mapping):
        raise ValueError(f"state_dict: expected mapping, got {type(payload.get('state_dict')).__name__}")
    if not isinstance(payload.get("hyper_parameters"), Mapping):
        raise ValueError(f"hyper_parameters: expected mapping, got {type(payload.get('hyper_parameters')).__name__}")
    return payload


def map_state_key(key: str, mapping: Mapping[str, str] | None = None) -> str:
    """Map one source state key by the longest explicit prefix."""
    rules = dict(SOURCE_STATE_KEY_MAP)
    if mapping:
        rules.update(mapping)
    for source_prefix, target_prefix in sorted(rules.items(), key=lambda item: len(item[0]), reverse=True):
        if key.startswith(source_prefix):
            return target_prefix + key[len(source_prefix) :]
    return key


def map_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    mapping: Mapping[str, str] | None = None,
) -> OrderedDict[str, torch.Tensor]:
    """Apply the explicit source-key map while rejecting collisions."""
    mapped: OrderedDict[str, torch.Tensor] = OrderedDict()
    for source_key, value in state_dict.items():
        new_key = map_state_key(source_key, mapping)
        if new_key in mapped:
            raise ValueError(f"state_dict: expected unique mapped key, got {new_key!r}")
        mapped[new_key] = value
    return mapped


def _selected_adapter(hparams: Mapping[str, Any], requested: str) -> tuple[str, str]:
    primary = str(hparams.get("primary_adapter", ""))
    if not primary:
        primary = "gallery" if hparams.get("query_encoder") == "separate" else "shared"
    selected = "shared" if requested == "gallery" and primary == "shared" else requested
    suffix = ".lora_A" if selected == primary else f".extra_lora_A.{selected}"
    return selected, suffix


def _lora_scale(hparams: Mapping[str, Any], adapter: str) -> float:
    configs = hparams.get("adapter_configs")
    raw = configs.get(adapter) if isinstance(configs, Mapping) else None
    if raw is None:
        vision = hparams.get("vision_config", {})
        raw = vision.get("lora") if isinstance(vision, Mapping) else None
    config = validate_lora_config(raw)
    if config is None:
        raise ValueError(f"adapter_config.{adapter}: expected enabled LoRA config, got missing")
    return float(config["alpha"]) / int(config["rank"])


def merge_lora_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    hparams: Mapping[str, Any],
    *,
    adapter: str,
) -> tuple[OrderedDict[str, torch.Tensor], int]:
    """Fold one named adapter into dense weights using float32 accumulation."""
    selected, a_suffix = _selected_adapter(hparams, adapter)
    prefixes = sorted(key[: -len(a_suffix)] for key in state_dict if key.endswith(a_suffix))
    any_lora = any(".lora_A" in key or ".extra_lora_A." in key for key in state_dict)
    if not prefixes:
        configured = CheckpointSpec.from_hparams(hparams).lora is not None
        if configured or any_lora:
            raise ValueError(f"adapter: expected tensors for {selected!r}, got none")
        return OrderedDict(state_dict), 0
    scale = _lora_scale(hparams, selected)
    merged = OrderedDict(state_dict)
    b_suffix = a_suffix.replace("lora_A", "lora_B")
    for prefix in prefixes:
        key_a, key_b, key_w = prefix + a_suffix, prefix + b_suffix, prefix + ".weight"
        if key_b not in merged or key_w not in merged:
            raise ValueError(f"state_dict: expected adapter triplet at {prefix!r}, got incomplete")
        matrix_a, matrix_b, weight = merged[key_a], merged[key_b], merged[key_w]
        if matrix_b.shape[1] != matrix_a.shape[0] or weight.shape != (matrix_b.shape[0], matrix_a.shape[1]):
            raise ValueError(f"state_dict: expected matching LoRA shapes at {prefix!r}, got mismatch")
        delta = scale * (matrix_b.float() @ matrix_a.float())
        merged[key_w] = (weight.float() + delta).to(weight.dtype)
    for key in list(merged):
        if ".lora_A" in key or ".lora_B" in key or ".extra_lora_A." in key or ".extra_lora_B." in key:
            del merged[key]
    return merged, len(prefixes)


def slim_hparams(hparams: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only hyperparameters consumed by the slim inference constructor."""
    spec = CheckpointSpec.from_hparams(hparams)
    vision = dict(hparams["vision_config"])
    clean_vision = {key: vision[key] for key in _VISION_KEYS if key in vision and key != "lora"}
    output = {
        "schema_version": 1,
        "vision_config": clean_vision,
        "embed_dim": spec.embed_dim,
        "query_encoder": "shared",
        "adapter_names": ["shared"],
    }
    if spec.bound_head is not None:
        output["bound_head"] = dict(spec.bound_head)
    return output


def export_model_state(
    state_dict: Mapping[str, torch.Tensor],
    hparams: Mapping[str, Any],
    output_path: str | Path,
    *,
    mode: str = "error",
) -> ArtifactInfo:
    """Export a trainable model state as dense shared or named-role adapters."""
    spec = CheckpointSpec.from_hparams(hparams)
    if spec.query_encoder == "shared":
        state, _ = merge_lora_state_dict(state_dict, hparams, adapter="shared")
        clean = slim_hparams(hparams)
    else:
        state = OrderedDict(state_dict)
        vision = dict(hparams["vision_config"])
        clean = {
            "schema_version": 1,
            "vision_config": vision,
            "embed_dim": spec.embed_dim,
            "query_encoder": "separate",
            "adapter_names": ["gallery", "query"],
        }
        if spec.bound_head is not None:
            clean["bound_head"] = dict(spec.bound_head)
    payload = {"state_dict": state, "hyper_parameters": clean}
    return atomic_write(output_path, payload, kind="torch", mode=mode)


def export_checkpoint(
    input_path: str | Path,
    output_path: str | Path,
    *,
    source_key_mapping: Mapping[str, str] | None = None,
    adapter_names: Sequence[str] = ("gallery",),
    mode: str = "error",
) -> ArtifactInfo:
    """Merge one adapter and atomically emit a slim inference checkpoint."""
    if len(adapter_names) != 1:
        raise ValueError(f"adapter_names: expected one dense export role, got {list(adapter_names)!r}")
    payload = load_checkpoint_payload(input_path)
    hparams = payload["hyper_parameters"]
    merged, _ = merge_lora_state_dict(payload["state_dict"], hparams, adapter=adapter_names[0])
    output = {
        "state_dict": map_state_dict(merged, source_key_mapping),
        "hyper_parameters": slim_hparams(hparams),
    }
    return atomic_write(output_path, output, kind="torch", mode=mode)


__all__ = [
    "CheckpointSpec",
    "SOURCE_STATE_KEY_MAP",
    "export_checkpoint",
    "export_model_state",
    "load_checkpoint_payload",
    "map_state_dict",
    "map_state_key",
    "merge_lora_state_dict",
    "slim_hparams",
]

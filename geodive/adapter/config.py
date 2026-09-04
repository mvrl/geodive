"""Typed recipes for adapter training and checkpoint export."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Mapping

from geodive.config import ConfigError, ScriptConfig, load_mapping, load_typed_config


@dataclass(frozen=True)
class DatasetRefs:
    """Identify external dataset snapshots and instance metadata."""

    git10m_id: str
    git10m_revision: str | None
    dense20k_id: str
    dense20k_revision: str | None
    instance_metadata: str


@dataclass(frozen=True)
class LoraOptions:
    """Configure one adapter set."""

    rank: int
    alpha: int
    dropout: float
    targets: tuple[str, ...]


@dataclass(frozen=True)
class ModelOptions:
    """Configure the frozen backbone and query adapter role."""

    backbone: str
    query_encoder: str
    lora: LoraOptions


@dataclass(frozen=True)
class BoundLossOptions:
    """Accept disabled bound options solely for recipe and checkpoint compatibility."""

    enabled: bool
    kind: str
    quantile: float
    weight: float
    hidden: int

    def checkpoint_hparams(self) -> dict[str, bool | str | float]:
        """Preserve the inert bound fields in Lightning checkpoint metadata."""
        if self.enabled:
            raise ValueError("loss.bound.enabled: expected false (compatibility-only input), got true")
        return {
            "bound_enabled": self.enabled, "bound_kind": self.kind,
            "bound_quantile": self.quantile, "bound_weight": self.weight,
        }


@dataclass(frozen=True)
class LossOptions:
    """Configure retrieval loss and accept legacy disabled bound metadata."""

    temperature_i2i: float
    duplicate_anchor_mask: bool
    bound: BoundLossOptions


@dataclass(frozen=True)
class CropOptions:
    """Configure square context crops."""

    padding: float
    min_pixels: int


@dataclass(frozen=True)
class InstanceOptions:
    """Configure Git-10M instance metadata and split inputs."""

    imagery: str
    metadata: str
    location_index: str
    spatial_split: str
    spatial_split_key: str
    target_mode: str
    min_pixel_area: int
    min_anchor_zoom: int
    max_anchor_zoom: int
    val_ratio: float
    split_seed: int
    max_train_samples: int | None
    max_val_samples: int | None


@dataclass(frozen=True)
class OptimizerOptions:
    """Configure an optimizer recipe."""

    learning_rate: float
    weight_decay: float
    warmup_steps: int


@dataclass(frozen=True)
class TrainerOptions:
    """Configure the training loop."""

    batch_size: int
    accumulate_grad_batches: int
    epochs: int


@dataclass(frozen=True, kw_only=True)
class TrainConfig(ScriptConfig):
    """Configure image adapter training."""

    task: str
    profile: str
    workers: int
    model: ModelOptions
    loss: LossOptions
    data: CropOptions
    instances: InstanceOptions
    optimizer: OptimizerOptions
    trainer: TrainerOptions


@dataclass(frozen=True, kw_only=True)
class ExportCheckpointConfig(ScriptConfig):
    """Configure slim checkpoint export."""

    input: str
    source_key_mapping: Mapping[str, str]
    adapter_names: tuple[str, ...]


def training_profiles() -> dict[str, tuple[str | None, int]]:
    """Return training profiles whose model and data implementations are present."""
    profiles = {"paper": (None, 1024), "heldout_overlap": (None, 1024)}
    if find_spec("geodive.adapter.tiny") is not None and find_spec("geodive.data.synthetic") is not None:
        from geodive.adapter.tiny import TRAIN_PROFILES

        profiles.update(TRAIN_PROFILES)
    return profiles


def load_train_config(path: str | Path) -> ScriptConfig:
    """Load an image or text training recipe."""
    raw = load_mapping(path)
    if raw.get("task") == "text":
        from geodive.text_config import TextTrainConfig, validate_text_config

        config = load_typed_config(path, TextTrainConfig)
        validate_text_config(config)
        return config
    config = load_typed_config(path, TrainConfig, defaults={"workers": 0})
    profiles = training_profiles()
    if config.profile not in profiles:
        raise ConfigError(f"profile: expected one of {sorted(profiles)}, got unknown preset {config.profile!r}")
    if config.loss.bound.enabled:
        raise ConfigError("loss.bound.enabled: expected false (compatibility-only input), got true")
    from geodive.adapter.model import resolve_backbone

    resolve_backbone(config.model.backbone)
    return config


def load_export_config(path: str | Path) -> ExportCheckpointConfig:
    """Load one checkpoint export recipe."""
    config = load_typed_config(path, ExportCheckpointConfig)
    if len(config.adapter_names) != 1 or config.adapter_names[0] not in {
        "shared", "gallery", "query",
    }:
        raise ConfigError(
            "adapter_names: expected one of shared, gallery, or query, "
            f"got {list(config.adapter_names)!r}"
        )
    return config


__all__ = [
    "DatasetRefs", "LoraOptions", "ModelOptions", "BoundLossOptions", "LossOptions",
    "CropOptions", "InstanceOptions", "OptimizerOptions", "TrainerOptions",
    "TrainConfig", "ExportCheckpointConfig", "load_train_config", "load_export_config",
    "training_profiles",
]

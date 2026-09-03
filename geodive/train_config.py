"""Define the typed option blocks of the data, train, and cache configurations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetRefs:
    """Identify external dataset snapshots and instance metadata."""

    git10m_id: str
    git10m_revision: str
    dense20k_id: str
    dense20k_revision: str
    instance_metadata: str


@dataclass(frozen=True)
class CaptionOptions:
    """Describe caption preparation inputs."""

    preset: str
    context_roots: tuple[str, ...]
    example_ids: tuple[int, ...]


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
    frozen_backbone: bool
    query_encoder: str
    lora: LoraOptions


@dataclass(frozen=True)
class BoundLossOptions:
    """Configure the optional bound regression objective."""

    enabled: bool
    kind: str
    quantile: float
    weight: float
    hidden: int
    max_descendants: int


@dataclass(frozen=True)
class LossOptions:
    """Configure retrieval and optional bound losses."""

    temperature_i2i: float
    duplicate_anchor_mask: bool
    bound: BoundLossOptions


@dataclass(frozen=True)
class CropOptions:
    """Configure square context crops."""

    padding: float
    min_pixels: int
    fill: str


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

    name: str
    learning_rate: float
    weight_decay: float
    warmup_steps: int


@dataclass(frozen=True)
class TrainerOptions:
    """Configure the training loop."""

    batch_size: int
    accumulate_grad_batches: int
    epochs: int


__all__ = [
    "DatasetRefs", "CaptionOptions", "LoraOptions", "ModelOptions", "BoundLossOptions", "LossOptions", "CropOptions", "InstanceOptions", "OptimizerOptions", "TrainerOptions",
]

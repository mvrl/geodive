"""Typed recipes for the text-retrieval lane."""

from __future__ import annotations

from dataclasses import dataclass

from geodive.config import ConfigError, ScriptConfig


@dataclass(frozen=True)
class TextEncoderOptions:
    """Configure one aligned OpenCLIP checkpoint."""

    type: str
    model_name: str
    pretrained: str
    checkpoint: str

    def as_mapping(self) -> dict[str, str]:
        """Return arguments accepted by the encoder registry."""
        values = {"type": self.type, "model_name": self.model_name}
        if self.pretrained:
            values["pretrained"] = self.pretrained
        if self.checkpoint:
            values["checkpoint"] = self.checkpoint
        return values


@dataclass(frozen=True)
class TextLoraOptions:
    """Configure packed-attention LoRA adaptation."""

    rank: int
    alpha: float
    targets: tuple[str, ...]


@dataclass(frozen=True)
class TextDataOptions:
    """Configure caption and tile training inputs."""

    captions: str
    tiles: str
    dataset: str
    image_size: int
    max_captions: int
    validation_regions: int
    min_words: int
    validation_queries: int


@dataclass(frozen=True)
class TextOptimizerOptions:
    """Configure the text adapter optimizer."""

    learning_rate: float
    weight_decay: float


@dataclass(frozen=True)
class TextTrainerOptions:
    """Configure the text adapter loop."""

    batch_size: int
    epochs: int


@dataclass(frozen=True, kw_only=True)
class TextTrainConfig(ScriptConfig):
    """Configure aligned image and text tower adaptation."""

    task: str
    encoder: TextEncoderOptions
    lora: TextLoraOptions
    data: TextDataOptions
    optimizer: TextOptimizerOptions
    trainer: TextTrainerOptions


@dataclass(frozen=True, kw_only=True)
class TextCacheConfig(ScriptConfig):
    """Configure caption-query encoding over an image gallery cache."""

    mode: str
    source_cache: str
    captions: str
    encoder: TextEncoderOptions
    batch_size: int
    max_queries: int
    sampling_seed: int
    category_column: str
    query_id_column: str


@dataclass(frozen=True, kw_only=True)
class TextSubsetConfig(ScriptConfig):
    """Configure a complete-site text cache subset."""

    mode: str
    source_cache: str
    n_sites: int
    subset_seed: int


@dataclass(frozen=True, kw_only=True)
class TextReportConfig(ScriptConfig):
    """Configure text-result aggregation."""

    mode: str
    input_root: str
    cells_dir: str
    seeds: tuple[int, ...]
    folds: tuple[int, ...]
    budget_pcts: tuple[float, ...]
    expected_queries: int


def _positive(field: str, value: int | float) -> None:
    if value <= 0:
        raise ConfigError(f"{field}: expected positive value, got {value}")


def validate_text_config(config: ScriptConfig) -> None:
    """Validate text-only combinations without loading artifacts."""
    if isinstance(config, TextTrainConfig):
        if config.encoder.type != "open_clip":
            raise ConfigError(f"encoder.type: expected open_clip, got {config.encoder.type}")
        _positive("lora.rank", config.lora.rank)
        if not config.lora.targets:
            raise ConfigError(
                f"lora.targets: expected non-empty list, got {list(config.lora.targets)}"
            )
        if len(set(config.lora.targets)) != len(config.lora.targets):
            raise ConfigError(
                f"lora.targets: expected unique suffixes, got {list(config.lora.targets)}"
            )
    if isinstance(config, TextCacheConfig):
        _positive("batch_size", config.batch_size)
        _positive("max_queries", config.max_queries)
        if config.sampling_seed < 0:
            raise ConfigError(f"sampling_seed: expected non-negative integer, got {config.sampling_seed}")
    if isinstance(config, TextReportConfig):
        segment = config.cells_dir
        if not segment or "/" in segment or segment in {".", ".."}:
            raise ConfigError(
                f"cells_dir: expected a single non-empty path segment, got {segment}"
            )
    if isinstance(config, TextSubsetConfig):
        _positive("n_sites", config.n_sites)
        if config.subset_seed < 0:
            raise ConfigError(
                f"subset_seed: expected non-negative integer, got {config.subset_seed}"
            )


__all__ = [
    "TextCacheConfig", "TextOptimizerOptions",
    "TextReportConfig", "TextSubsetConfig", "TextTrainerOptions", "TextTrainConfig",
    "validate_text_config",
]

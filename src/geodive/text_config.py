"""Define typed configuration schemas for the text retrieval lane."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from geodive.config import OptimizerOptions, StageConfig, TrainerOptions


@dataclass(frozen=True)
class CaptionModelOptions:
    """Configure the caption model runtime."""

    name: str
    tensor_parallel: int
    session_length: int
    cache_fraction: float


@dataclass(frozen=True)
class CaptionGenerationOptions:
    """Configure deterministic caption decoding."""

    prompt: str
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    padding_fraction: float
    min_padding_pixels: int


@dataclass(frozen=True)
class CaptionShardOptions:
    """Configure one resumable caption shard."""

    count: int
    index: int
    chunk_size: int


@dataclass(frozen=True, kw_only=True)
class CaptionDataConfig(StageConfig):
    """Configure caption-corpus generation."""

    preset: str
    mode: str
    sample_manifest: str
    instance_metadata: str
    context: str
    tiles: str
    dataset: str
    tag_vocab: str
    model: CaptionModelOptions
    generation: CaptionGenerationOptions
    shard: CaptionShardOptions


@dataclass(frozen=True, kw_only=True)
class CaptionMergeConfig(StageConfig):
    """Configure deterministic caption-shard merging."""

    preset: str
    mode: str
    inputs: tuple[str, ...]
    identity_column: str


@dataclass(frozen=True, kw_only=True)
class TextContextConfig(StageConfig):
    """Configure settlement and land-cover context construction."""

    preset: str
    mode: str
    tile_ids: str
    settlement_raster: str
    landcover_root: str
    max_cells: int
    skip_landcover: bool


@dataclass(frozen=True, kw_only=True)
class CaptionExampleConfig(StageConfig):
    """Configure the caption-example renderer."""

    preset: str
    mode: str
    captions: str
    instance_metadata: str
    tiles: str
    dataset: str
    example_ids: tuple[int, ...]
    padding_fraction: float
    min_padding_pixels: int
    wrap: int
    dpi: int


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


@dataclass(frozen=True, kw_only=True)
class TextTrainConfig(StageConfig):
    """Configure aligned image and text tower adaptation."""

    task: str
    encoder: TextEncoderOptions
    lora: TextLoraOptions
    data: TextDataOptions
    optimizer: OptimizerOptions
    trainer: TrainerOptions


@dataclass(frozen=True, kw_only=True)
class TextCacheConfig(StageConfig):
    """Configure caption-query encoding over an image gallery cache."""

    preset: str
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
class TextSubsetConfig(StageConfig):
    """Configure a complete-site text cache subset."""

    preset: str
    mode: str
    source_cache: str
    n_sites: int
    subset_seed: int


@dataclass(frozen=True, kw_only=True)
class TextOtmConfig(StageConfig):
    """Configure the text on-policy tree-model comparison."""

    arm_spec: str
    preset: str
    timed: bool
    cache: str
    budget_pcts: tuple[float, ...]
    k_values: tuple[int, ...]
    folds: int
    seeds: tuple[int, ...]
    rounds: int
    warm_epochs: int
    onpolicy_epochs: int
    learning_rate: float
    quantile: float
    mining: str
    weighting: str
    support_mix: float
    evaluate_round_zero: bool


@dataclass(frozen=True, kw_only=True)
class TextRlConfig(StageConfig):
    """Configure behavior-cloning pointer cells for text retrieval."""

    arm_spec: str
    preset: str
    timed: bool
    cache: str
    budget_pcts: tuple[float, ...]
    k_values: tuple[int, ...]
    seeds: tuple[int, ...]
    folds: tuple[int, ...]
    policy_validation_fraction: float
    reinforcement_epochs: int


@dataclass(frozen=True, kw_only=True)
class TextReportConfig(StageConfig):
    """Configure text-result aggregation."""

    mode: str
    input_root: str
    seeds: tuple[int, ...]
    folds: tuple[int, ...]
    budget_pcts: tuple[float, ...]
    expected_queries: int


_DATA_TYPES = {
    "captions": CaptionDataConfig,
    "caption_merge": CaptionMergeConfig,
    "context": TextContextConfig,
    "caption_example": CaptionExampleConfig,
}


def resolve_text_preset(raw: dict[str, Any]) -> dict[str, Any]:
    """Replace a text preset catalog with its selected block."""
    if raw.get("stage") not in {"data", "cache", "compare"} or "presets" not in raw:
        return raw
    presets, selected = raw.get("presets"), raw.get("preset")
    if not isinstance(presets, dict) or selected not in presets:
        choices = sorted(presets) if isinstance(presets, dict) else []
        raise _error(f"preset: expected one of {choices}, got {selected!r}")
    block = presets[selected]
    if not isinstance(block, dict):
        raise _error(f"presets.{selected}: expected mapping, got {type(block).__name__}")
    result = {key: value for key, value in raw.items() if key != "presets"}
    overlap = sorted(set(result).intersection(block))
    if overlap:
        raise _error(f"presets.{selected}: expected unique resolved keys, got {overlap}")
    result.update(block)
    return result


def build_text_stage_config(
    raw: dict[str, Any], stage: str, builder: Callable[[type, Any, str], Any]
) -> StageConfig | None:
    """Build a specialized text schema when the resolved config selects one."""
    config_type = None
    if stage == "data":
        config_type = _DATA_TYPES.get(raw.get("mode"))
    elif stage == "train" and raw.get("task") == "text":
        config_type = TextTrainConfig
    elif stage == "cache" and raw.get("mode") == "text":
        config_type = TextCacheConfig
    elif stage == "cache" and raw.get("mode") == "subset" and "n_sites" in raw:
        config_type = TextSubsetConfig
    elif stage == "compare" and "parameters" not in raw and raw.get("preset") == "otm.text_s74":
        config_type = TextOtmConfig
    elif stage == "compare" and "parameters" not in raw and raw.get("preset") == "rl_pointer.text_s74":
        config_type = TextRlConfig
    elif stage == "report" and raw.get("mode") == "rlp_text":
        config_type = TextReportConfig
    if config_type is None:
        return None
    config = builder(config_type, raw, "config")
    validate_text_config(config)
    return config


def _error(message: str) -> ValueError:
    from geodive.config import ConfigError

    return ConfigError(message)


def _positive(field: str, value: int | float) -> None:
    if value <= 0:
        raise _error(f"{field}: expected positive value, got {value}")


def validate_text_config(config: StageConfig) -> None:
    """Validate text-only combinations without loading artifacts."""
    if isinstance(config, CaptionDataConfig):
        _positive("shard.count", config.shard.count)
        if not 0 <= config.shard.index < config.shard.count:
            raise _error(f"shard.index: expected value in [0, {config.shard.count}), got {config.shard.index}")
        _positive("shard.chunk_size", config.shard.chunk_size)
        if config.generation.prompt != "v8_terse_exemplars":
            raise _error(f"generation.prompt: expected v8_terse_exemplars, got {config.generation.prompt}")
        crop = (config.generation.padding_fraction, config.generation.min_padding_pixels)
        if crop != (0.3, 16):
            raise _error(f"generation crop: expected (0.3, 16), got {crop}")
    if isinstance(config, CaptionMergeConfig) and not config.inputs:
        raise _error("inputs: expected non-empty caption shard patterns, got empty")
    if isinstance(config, TextContextConfig):
        _positive("max_cells", config.max_cells)
    if isinstance(config, CaptionExampleConfig) and len(config.example_ids) != 2:
        raise _error(f"example_ids: expected two instance ids, got {list(config.example_ids)}")
    if isinstance(config, TextTrainConfig):
        if config.encoder.type != "open_clip":
            raise _error(f"encoder.type: expected open_clip, got {config.encoder.type}")
        _positive("lora.rank", config.lora.rank)
        expected = ("q_proj", "k_proj", "v_proj", "out_proj", "c_fc", "c_proj")
        if config.lora.targets != expected:
            raise _error(f"lora.targets: expected {list(expected)}, got {list(config.lora.targets)}")
        if config.optimizer.name.lower() != "adamw":
            raise _error(f"optimizer.name: expected adamw, got {config.optimizer.name}")
        if config.trainer.accumulate_grad_batches != 1:
            raise _error(f"trainer.accumulate_grad_batches: expected 1, got {config.trainer.accumulate_grad_batches}")
    if isinstance(config, TextCacheConfig):
        _positive("batch_size", config.batch_size)
        _positive("max_queries", config.max_queries)
        if config.sampling_seed < 0:
            raise _error(f"sampling_seed: expected non-negative integer, got {config.sampling_seed}")
    if isinstance(config, TextSubsetConfig):
        _positive("n_sites", config.n_sites)
        if config.subset_seed != 0:
            raise _error(f"subset_seed: expected 0, got {config.subset_seed}")
    if isinstance(config, TextOtmConfig) and config.quantile != 0.9:
        raise _error(f"quantile: expected 0.9, got {config.quantile}")
    if isinstance(config, TextRlConfig) and config.reinforcement_epochs != 0:
        raise _error(f"reinforcement_epochs: expected 0 for BC-only cells, got {config.reinforcement_epochs}")


__all__ = [
    "CaptionDataConfig", "CaptionExampleConfig", "CaptionMergeConfig",
    "TextCacheConfig", "TextContextConfig", "TextOtmConfig", "TextReportConfig",
    "TextRlConfig", "TextSubsetConfig", "TextTrainConfig", "build_text_stage_config",
    "resolve_text_preset", "validate_text_config",
]

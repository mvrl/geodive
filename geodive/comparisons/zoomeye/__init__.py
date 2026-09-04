"""Expose ZoomEye manifest construction and comparison presets."""

from geodive.comparisons.config import LLAVA_MODEL, QWEN3_MODEL
from geodive.comparisons.zoomeye.build_manifest import PRESETS as MANIFEST_PRESETS
from geodive.comparisons.zoomeye.run import PRESETS as RUN_PRESETS

PRESETS = (*MANIFEST_PRESETS, *RUN_PRESETS)

__all__ = ["LLAVA_MODEL", "PRESETS", "QWEN3_MODEL"]

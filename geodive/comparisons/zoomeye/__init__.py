"""Expose the two registered ZoomEye comparison presets."""

from geodive.comparisons.config import LLAVA_MODEL, QWEN3_MODEL
from geodive.comparisons.zoomeye.run import PRESETS

__all__ = ["LLAVA_MODEL", "PRESETS", "QWEN3_MODEL"]

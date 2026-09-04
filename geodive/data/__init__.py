"""Data loading and query-crop helpers."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "Dense20KEvalSet": ("geodive.data.evalset", "Dense20KEvalSet"),
    "EvalSet": ("geodive.data.gallery", "EvalSet"),
    "IMAGE_QUERY_CROP": ("geodive.data.crops", "IMAGE_QUERY_CROP"),
    "ImageQuery": ("geodive.data.gallery", "ImageQuery"),
    "InstanceDataModule": ("geodive.data.instances", "InstanceDataModule"),
    "build_evalset": ("geodive.data.gallery", "build_evalset"),
    "crop_query": ("geodive.data.crops", "crop_query"),
    "image_to_rgb": ("geodive.data.crops", "image_to_rgb"),
    "load_tiled_imagery": ("geodive.data.gallery", "load_tiled_imagery"),
    "read_instance_metadata": (
        "geodive.data.instances", "read_instance_metadata",
    ),
}


def __getattr__(name: str):
    """Load the public data surface without burdening evaluation-only imports."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value

__all__ = [
    "Dense20KEvalSet", "EvalSet", "IMAGE_QUERY_CROP", "ImageQuery",
    "InstanceDataModule", "build_evalset", "crop_query", "image_to_rgb",
    "load_tiled_imagery", "read_instance_metadata",
]

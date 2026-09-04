"""Cache builders and schema validation."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "CacheExpectation": ("geodive.cache.schema", "CacheExpectation"),
    "build_image_cache": ("geodive.cache.image", "build_image_cache"),
    "build_patch_cache": ("geodive.cache.patches", "build_patch_cache"),
    "load_bound_cache": ("geodive.cache.store", "load_bound_cache"),
    "validate_bound_cache": ("geodive.cache.schema", "validate_bound_cache"),
    "validate_patch_cache": ("geodive.cache.schema", "validate_patch_cache"),
    "write_bound_cache": ("geodive.cache.store", "write_bound_cache"),
}


def __getattr__(name: str):
    """Load the public cache surface without burdening config-only imports."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value


__all__ = [
    "CacheExpectation",
    "build_image_cache",
    "build_patch_cache",
    "load_bound_cache",
    "validate_bound_cache",
    "validate_patch_cache",
    "write_bound_cache",
]

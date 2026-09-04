"""Bound heads, targets, calibration, and serialization."""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "HEAD_GROUPS": ("geodive.bounds.registry", "HEAD_GROUPS"),
    "HEAD_SPECS": ("geodive.bounds.registry", "HEAD_SPECS"),
    "FitOptions": ("geodive.bounds.fit", "FitOptions"),
    "HeadBundle": ("geodive.bounds.bundle", "HeadBundle"),
    "HeadRecord": ("geodive.bounds.bundle", "HeadRecord"),
    "HeadScorer": ("geodive.bounds.heads", "HeadScorer"),
    "HeadSpec": ("geodive.bounds.registry", "HeadSpec"),
    "exact_descendant_maxima": (
        "geodive.bounds.targets",
        "exact_descendant_maxima",
    ),
    "expand_head_spec": ("geodive.bounds.registry", "expand_head_spec"),
    "fit_head": ("geodive.bounds.fit", "fit_head"),
    "get_head_spec": ("geodive.bounds.registry", "get_head_spec"),
    "object_ancestor_gaps": ("geodive.bounds.targets", "object_ancestor_gaps"),
    "oracle_priority": ("geodive.bounds.targets", "oracle_priority"),
    "read_head_bundle": ("geodive.bounds.bundle", "read_head_bundle"),
    "write_head_bundle": ("geodive.bounds.bundle", "write_head_bundle"),
}


def __getattr__(name: str):
    """Load the public bound surface without burdening config-only imports."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value


__all__ = [
    "HEAD_GROUPS",
    "HEAD_SPECS",
    "FitOptions",
    "HeadBundle",
    "HeadRecord",
    "HeadScorer",
    "HeadSpec",
    "exact_descendant_maxima",
    "expand_head_spec",
    "fit_head",
    "get_head_spec",
    "object_ancestor_gaps",
    "oracle_priority",
    "read_head_bundle",
    "write_head_bundle",
]

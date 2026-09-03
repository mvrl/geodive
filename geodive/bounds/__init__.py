"""Expose fitted-head, bundle, registry, and target contracts."""

from geodive.bounds.bundle import HeadBundle, HeadRecord, read_head_bundle, write_head_bundle
from geodive.bounds.fit import FitOptions, fit_head
from geodive.bounds.heads import HeadScorer
from geodive.bounds.registry import HEAD_SPECS, HeadSpec, get_head_spec
from geodive.bounds.targets import exact_descendant_maxima, object_ancestor_gaps, oracle_priority

__all__ = [
    "HEAD_SPECS",
    "FitOptions",
    "HeadBundle",
    "HeadRecord",
    "HeadScorer",
    "HeadSpec",
    "exact_descendant_maxima",
    "fit_head",
    "get_head_spec",
    "object_ancestor_gaps",
    "oracle_priority",
    "read_head_bundle",
    "write_head_bundle",
]

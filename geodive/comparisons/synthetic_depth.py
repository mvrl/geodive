"""Preserve the import name for the archival synthetic depth comparison."""

import sys

from geodive.comparisons.archival import synthetic_depth as _implementation

sys.modules[__name__] = _implementation

"""Preserve the import name for the archival adapter overlap comparison."""

import sys

from geodive.comparisons.archival import adapter_overlap as _implementation

sys.modules[__name__] = _implementation

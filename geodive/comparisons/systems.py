"""Preserve the import name for the archival systems comparison."""

import sys

from geodive.comparisons.archival import systems as _implementation

sys.modules[__name__] = _implementation

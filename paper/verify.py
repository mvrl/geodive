"""Verify the publication bundle."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.reports.verify import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run bundle verification from one YAML configuration."""
    return run_script(
        {"verify": execute}, argv, description="Verify GeoDIVE artifacts.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Build publication tables and manifests."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.reports.runner import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Build tables from one YAML configuration."""
    return run_script(
        {"report": execute}, argv, description="Build GeoDIVE publication tables.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

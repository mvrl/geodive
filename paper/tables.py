"""Build publication tables and manifests."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.publication.runner import execute
from geodive.publication.config import load_report_config
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Build tables from one YAML configuration."""
    return run_script(
        load_report_config,
        execute,
        argv,
        name="paper/tables.py",
        description="Build GeoDIVE publication tables.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

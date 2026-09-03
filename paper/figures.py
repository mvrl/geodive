"""Render publication figures."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.reports.figures import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Render figures from one YAML configuration."""
    return run_script(
        {"figures": execute}, argv, description="Render GeoDIVE figures.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

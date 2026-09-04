"""Render publication figures."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.reports.figure_config import load_figure_config
from geodive.reports.figures import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Render figures from one YAML configuration."""
    return run_script(
        load_figure_config, execute, argv, name="paper/figures.py",
        description="Render GeoDIVE figures.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Fit one set of bound heads."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.bounds.runner import execute
from geodive.bounds.config import load_fit_config
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run head fitting from one YAML configuration."""
    return run_script(
        load_fit_config,
        execute,
        argv,
        name="run/fit.py",
        description="Fit GeoDIVE bound heads.",
        device=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

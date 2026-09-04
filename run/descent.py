"""Run one descent experiment."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.descent.config import load_descent_config
from geodive.descent.runner import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run descent from one YAML configuration."""
    return run_script(
        load_descent_config,
        execute,
        argv,
        name="run/descent.py",
        description="Evaluate GeoDIVE descent.",
        device=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

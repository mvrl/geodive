"""Run one comparison experiment."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.compare_config import load_compare_config
from geodive.comparisons.runner import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run a comparison from one YAML configuration."""
    return run_script(
        load_compare_config, execute, argv, name="eval/compare.py",
        description="Evaluate a GeoDIVE comparison.", device=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

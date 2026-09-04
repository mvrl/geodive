"""Run one comparison experiment."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.comparisons.config import load_compare_config
from geodive.comparisons.registry import dry_run_details
from geodive.comparisons.runner import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run a comparison from one YAML configuration."""
    return run_script(
        load_compare_config,
        execute,
        argv,
        name="run/compare.py",
        description="Evaluate a GeoDIVE comparison.",
        device=True,
        seed=True,
        dry_run_details=dry_run_details,
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""Export configured qualitative cases."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.qualitative.config import load_qualitative_config
from geodive.publication.qualitative import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Export qualitative cases from one YAML configuration."""
    return run_script(
        load_qualitative_config,
        execute,
        argv,
        name="paper/qualitative.py",
        description="Export GeoDIVE qualitative cases from the configured manifest.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

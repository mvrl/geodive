"""Run one descent experiment."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.descent_runner import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run descent from one YAML configuration."""
    return run_script(
        {"descent": execute}, argv, description="Evaluate GeoDIVE descent.",
        device=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

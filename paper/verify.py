"""Verify the publication bundle."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.publication.verification import execute
from geodive.publication.config import load_verify_config
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run bundle verification from one YAML configuration."""
    return run_script(
        load_verify_config,
        execute,
        argv,
        name="paper/verify.py",
        description="Verify GeoDIVE artifacts.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

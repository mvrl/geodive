"""Export one slim checkpoint."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.adapter.export import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run checkpoint export from one YAML configuration."""
    return run_script(
        {"export-checkpoint": execute}, argv,
        description="Export a slim GeoDIVE checkpoint.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

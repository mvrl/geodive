"""Export one slim checkpoint."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.adapter.export import execute
from geodive.script import run_script
from geodive.adapter.config import load_export_config


def main(argv: Sequence[str] | None = None) -> int:
    """Run checkpoint export from one YAML configuration."""
    return run_script(
        load_export_config,
        execute,
        argv,
        name="train/export.py",
        description="Export a slim GeoDIVE checkpoint.",
    )


if __name__ == "__main__":
    raise SystemExit(main())

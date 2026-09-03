"""Build or validate one data cache."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run cache construction or data validation."""
    from geodive.cache.runner import execute as execute_cache
    from geodive.data.runner import execute as execute_data

    return run_script(
        {"cache": execute_cache, "data": execute_data}, argv,
        description="Build or validate GeoDIVE data.", device=True, seed=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

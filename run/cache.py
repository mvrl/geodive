"""Build or validate one data cache."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.cache.config import DataConfig, load_cache_config
from geodive.script import run_script


def _execute(config, mode: str) -> None:
    if isinstance(config, DataConfig):
        from geodive.data.runner import execute
    else:
        from geodive.cache.runner import execute
    execute(config, mode)


def main(argv: Sequence[str] | None = None) -> int:
    """Run cache construction or data validation."""
    return run_script(
        load_cache_config,
        _execute,
        argv,
        name="run/cache.py",
        description="Build or validate GeoDIVE data.",
        device=True,
        seed=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

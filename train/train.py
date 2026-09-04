"""Train one image or text adapter."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.adapter.runner import execute
from geodive.script import run_script
from geodive.adapter.config import load_train_config


def main(argv: Sequence[str] | None = None) -> int:
    """Run adapter training from one YAML configuration."""
    return run_script(
        load_train_config,
        execute,
        argv,
        name="train/train.py",
        description="Train a GeoDIVE adapter.",
        device=True,
        seed=True,
        resume=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

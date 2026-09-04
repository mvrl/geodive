"""Run one reranking experiment."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.rerank.runner import execute
from geodive.rerank.config import load_rerank_config
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run reranking from one YAML configuration."""
    return run_script(
        load_rerank_config,
        execute,
        argv,
        name="run/rerank.py",
        description="Evaluate GeoDIVE reranking.",
        device=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

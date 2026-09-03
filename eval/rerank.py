"""Run one reranking experiment."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.rerank_runner import execute
from geodive.script import run_script


def main(argv: Sequence[str] | None = None) -> int:
    """Run reranking from one YAML configuration."""
    return run_script(
        {"rerank": execute}, argv, description="Evaluate GeoDIVE reranking.",
        device=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())

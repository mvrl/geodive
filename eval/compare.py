"""Run one comparison experiment."""

from __future__ import annotations

from collections.abc import Sequence

from geodive.comparisons.config import load_compare_config
from geodive.comparisons.rl_pointer.train import (
    CANONICAL_TARGET_RULE, TIE_PREVALENCE_THRESHOLD, UNIFORM_TARGET_RULE,
)
from geodive.comparisons.runner import execute
from geodive.script import run_script


def _dry_run_details(config):
    if not config.preset.startswith("rl_pointer."):
        return {}
    return {
        "tie_targets": {
            "source": "measured_train_exact_vstar_tie_prevalence",
            "threshold": TIE_PREVALENCE_THRESHOLD,
            "below_or_equal_threshold": CANONICAL_TARGET_RULE,
            "above_threshold": UNIFORM_TARGET_RULE,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run a comparison from one YAML configuration."""
    return run_script(
        load_compare_config, execute, argv, name="eval/compare.py",
        description="Evaluate a GeoDIVE comparison.", device=True,
        dry_run_details=_dry_run_details,
    )


if __name__ == "__main__":
    raise SystemExit(main())

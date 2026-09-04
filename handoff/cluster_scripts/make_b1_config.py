"""Write the visited_batch=1 slice configuration used by the P8c-1 cross-shape check.

usage: make_b1_config.py --src CANONICAL.yaml --dst SLICE.yaml --output rerank/paper_b1_slice.json

The slice keeps the canonical caches and record inputs but scores one arm, one budget and one candidate
universe with visited_batch 1, so the shipped batch size can be compared against the unbatched shape on
identical inputs. The adaptive record input is dropped: the adaptive surfaces are not part of the claim.
"""
from __future__ import annotations

import argparse
import sys

import yaml

SLICE_ARM = "sizeaware"
SLICE_BUDGET = 10.0
SLICE_UNIVERSE = "visited"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    with open(args.src) as handle:
        config = yaml.safe_load(handle)
    for key, value in (
        ("output", args.output), ("visited_batch", 1), ("arms", [SLICE_ARM]),
        ("budget_pcts", [SLICE_BUDGET]), ("candidate_universes", [SLICE_UNIVERSE]),
    ):
        config[key] = value
    config.pop("adaptive_records", None)
    with open(args.dst, "w") as handle:
        yaml.safe_dump(config, handle, sort_keys=True)
    print("wrote %s: arm=%s budget=%s universe=%s visited_batch=1"
          % (args.dst, SLICE_ARM, SLICE_BUDGET, SLICE_UNIVERSE))
    return 0


if __name__ == "__main__":
    sys.exit(main())

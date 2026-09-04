"""P8c-1: measure that visited-set scoring is shape independent (visited_batch 1 versus shipped).

usage: p8c1_compare.py --batched RECORDS.npz --single RECORDS.npz --output REPORT.json

Both inputs are lean outputs, so the comparison is lean-versus-lean on the overlapping keys
(seed, query, budget, arm, ranker) -> (reached, rank). Prints the identical count and the rank-difference
histogram, turning the cross-shape equality claim into a measurement. Exits 0; the verdict is data.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

import numpy as np

from geodive.reports.numbers_gate.records import current_records


def index(path: str) -> dict[tuple, tuple[int, int]]:
    records = current_records(path)
    arm = np.asarray(records.arm).astype(str)
    ranker = np.asarray(records.ranker).astype(str)
    return {
        (int(records.seed[i]), int(records.query[i]), round(float(records.budget[i]), 2),
         arm[i], ranker[i]): (int(records.reached[i]), int(records.rank[i]))
        for i in range(len(arm))
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batched", required=True)
    parser.add_argument("--single", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    batched, single = index(args.batched), index(args.single)
    shared = sorted(set(batched) & set(single))
    identical = sum(1 for key in shared if batched[key] == single[key])
    deltas = collections.Counter(single[key][1] - batched[key][1] for key in shared)
    reach_diff = sum(1 for key in shared if batched[key][0] != single[key][0])
    print("P8C1 shared_keys=%d identical=%d differing=%d reach_differing=%d"
          % (len(shared), identical, len(shared) - identical, reach_diff))
    print("P8C1 rank_delta_histogram (single minus batched):",
          dict(sorted(deltas.items())[:12]))
    print("P8C1 VERDICT %s" % ("shape independent on this slice"
                               if identical == len(shared) and shared else
                               "SHAPE DEPENDENT or empty overlap"))
    report = {
        "batched": args.batched, "single": args.single, "shared_keys": len(shared),
        "identical": identical, "differing": len(shared) - identical,
        "reach_differing": reach_diff,
        "rank_delta_histogram": {str(k): v for k, v in sorted(deltas.items())},
        "batched_rows": len(batched), "single_rows": len(single),
    }
    with open(args.output, "w") as handle:
        json.dump(report, handle, indent=1, sort_keys=True)
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())

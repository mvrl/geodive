"""Reference gate for one rerank summary, with the MaxSim R@1 question answered explicitly.

usage: rerank_gate_final.py --summary SUMMARY.json --refs REFERENCE_ROOT --output GATE.json

Prints one RERANK GATE line, then the mismatch breakdown split by MaxSim versus plain surfaces, so the
open question from rulings 125/126 (210 visited-set MaxSim cells failing on R@1 only) is answered by the
printed output alone. Exits 0 even on a failing verdict: the verdict is data for the guard, and a
non-zero exit here would abort the launcher before the cross-shape slice check runs.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

from geodive.reports.numbers_gate import compare_rerank_references

BASELINE_MISMATCHES = 210  # job 170354 gate, ruling 125/126
BASELINE_COMPARED = 551


def _text(row: object) -> str:
    return json.dumps(row, sort_keys=True, default=str).lower()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    parser.add_argument("--refs", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    with open(args.summary) as handle:
        summary = json.load(handle)
    gate = compare_rerank_references(summary, args.refs)
    mismatches = gate.get("mismatches") or []
    print("RERANK GATE status=%s compared=%s matches=%s mismatches=%s (baseline %s/%s)"
          % (gate.get("status"), gate.get("compared"), gate.get("matches"), len(mismatches),
             BASELINE_MISMATCHES, BASELINE_COMPARED))

    maxsim = [row for row in mismatches if "maxsim" in _text(row)]
    print("MAXSIM mismatches=%d (baseline %d); other mismatches=%d"
          % (len(maxsim), BASELINE_MISMATCHES, len(mismatches) - len(maxsim)))
    if len(maxsim) == 0 and mismatches:
        print("VERDICT the MaxSim surfaces CLOSED; remaining mismatches are elsewhere")
    elif not mismatches:
        print("VERDICT every reference surface matches")
    else:
        print("VERDICT MaxSim surfaces still failing")

    for field in ("metric", "key", "surface", "name"):
        seen = collections.Counter(
            str(row.get(field)) for row in mismatches if isinstance(row, dict) and field in row
        )
        if seen:
            print("by %s:" % field, dict(seen.most_common(12)))
    for row in mismatches[:10]:
        print("   ", json.dumps(row, sort_keys=True, default=str)[:300])

    with open(args.output, "w") as handle:
        json.dump(gate, handle, indent=1, sort_keys=True)
    print("wrote", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())

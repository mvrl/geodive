#!/usr/bin/env python3
"""Decisive acceptance check for the one-cell RL A/B.

Compares, for one cell, the lean run against the reference producer:

  1. the 400-epoch variance-head fit, which must stay BIT-IDENTICAL (it already is,
     which is what refuted the nondeterminism hypothesis -- so a regression here means
     the port broke something that previously worked);
  2. the BC stage for both arms -- selected epoch, validation NLL and target_rule --
     which is where the two runs diverged and which must now snap back.

Exit 0 only if the head is bit-identical AND both arms match the reference on epoch,
NLL and target rule. Prepared 2026-09-03 by Marshal II.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HEAD_KEYS = ("loss", "rmse", "mean_sigma", "std_sigma",
             "cover_k1", "cover_k0", "n_internal", "n_pos_rows")
# lean fit key -> reference fold_runs[0] key
ARMS = {"pointer": "bc", "pointwise": "pointwise_control"}


def _load(path):
    with open(path) as handle:
        return json.load(handle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", required=True, help="lean compare summary JSON")
    parser.add_argument("--ref", required=True, help="rl_pointer reference directory")
    parser.add_argument("--cell", default="s0f0", help="cell id, e.g. s0f0")
    parser.add_argument("--output", default=None, help="write the report here")
    args = parser.parse_args(argv)

    cell = args.cell
    ref_name = f"cell_s{cell[1]}_f{cell[3]}.json"
    lean = _load(args.lean)
    ref = _load(Path(args.ref) / ref_name)

    if cell not in lean.get("fit", {}):
        raise SystemExit(f"rl_onecell_check: lean summary has no fit[{cell}]; "
                         f"present: {sorted(lean.get('fit', {}))}")
    fold_runs = ref.get("fold_runs") or []
    if not fold_runs:
        raise SystemExit(f"rl_onecell_check: {ref_name} carries no fold_runs")
    lfit, rfit = lean["fit"][cell], fold_runs[0]

    report = {"cell": cell, "lean": args.lean, "reference": str(Path(args.ref) / ref_name),
              "head": {}, "arms": {}, "failures": []}

    # 1. head fit, compared on exact float repr
    lhead, rhead = lfit.get("head") or {}, rfit.get("head_fit") or {}
    for key in HEAD_KEYS:
        lv, rv = lhead.get(key), rhead.get(key)
        identical = repr(lv) == repr(rv)
        report["head"][key] = {"lean": lv, "reference": rv, "bit_identical": identical}
        if not identical:
            report["failures"].append(
                f"head.{key}: lean {lv!r} != reference {rv!r} (was bit-identical in job 170413)")

    # 2. BC stage for both arms
    for lean_key, ref_key in ARMS.items():
        larm, rarm = lfit.get(lean_key) or {}, rfit.get(ref_key) or {}
        lsel, rsel = larm.get("selected") or {}, rarm.get("selected") or {}
        entry = {
            "epochs": {"lean": larm.get("epochs"), "reference": rarm.get("epochs")},
            "val_nll": {"lean": lsel.get("nll"), "reference": rsel.get("nll")},
            "target_rule": {"lean": larm.get("target_rule"), "reference": rarm.get("target_rule")},
        }
        entry["epochs"]["match"] = entry["epochs"]["lean"] == entry["epochs"]["reference"]
        entry["val_nll"]["match"] = repr(entry["val_nll"]["lean"]) == repr(entry["val_nll"]["reference"])
        entry["target_rule"]["match"] = entry["target_rule"]["lean"] == entry["target_rule"]["reference"]
        report["arms"][f"{lean_key}->{ref_key}"] = entry
        for field in ("epochs", "val_nll", "target_rule"):
            if not entry[field]["match"]:
                report["failures"].append(
                    f"{lean_key}.{field}: lean {entry[field]['lean']!r} != "
                    f"reference {entry[field]['reference']!r}")

    report["status"] = "pass" if not report["failures"] else "fail"
    print(json.dumps(report, indent=1, sort_keys=True))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as handle:
            json.dump(report, handle, indent=1, sort_keys=True)
        print("wrote", args.output)
    for message in report["failures"]:
        print("HEADCHECK_FAILURE", message, file=sys.stderr)
    print("STATUS", report["status"])
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

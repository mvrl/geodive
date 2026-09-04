"""Gate one lean `geodive compare` output against its old-tree reference (read-only).

Prepared 2026-09-02 by Guard B (Marshal); run on the TGI login node from the lean deploy:
  uv run --locked --no-sync python slurm_logs/compare_gate.py --mode MODE ...

Modes
  table       lean summary+records vs a reference JSON carrying `table` and a legacy records npz
              (arms/arm/pct/seed/query/reached/rank). Cells at display precision (2 decimals) with
              the ruling-93 BOUNDARY class (exactly one display unit); records exact on
              (seed, query, arm, budget) -> (reached, rank), restricted to the arms present on both
              sides and to --seeds when given (mechanisms_v3 stores seed 0 only).
  tdm         lean summary+records vs tdm_fix_verify/verification.json (full_precision_cells.fixed,
              percent_float64) and run_ambient111.records.npz (legacy layout).
  rl_pointer  lean summary+records vs rl_pointer_v4: pooled cells from ninecell_summary.json
              (aggregate_eval_recomputed) and the nine cell_sXfY.json tables recomputed per cell
              from the lean records; per-cell record rows (seed, fold, query, pct) -> reached/rank
              against cell_sXfY.records.npz (that npz carries no arm column; the script infers the
              arm by recomputing reach and matching it to the cell table, and prints the inference).
  beam        lean summary+records vs tdm_adopt_v2/r2/beam/ambient111.records.npz (seed-0 beam and
              best-first rows). The reference columns (priorities/prio/trav/width/enc) are decoded
              and printed; reach/rank are compared per (width, traversal) for the TDM priority
              when the encoding permits. Documented heuristic: verify the printed layout on the
              first run before trusting the verdict.

Every mode writes one JSON (--output) with status, per-arm cell counts (exact/boundary/mismatch)
and record counts (exact/mismatch/missing), and prints the same summary.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from pathlib import Path

import numpy as np

from geodive.reports import numbers_gate as ng


def _resolve(*getters):
    """First helper that exists, across the pre- and post-restructure trees."""
    for get in getters:
        try:
            value = get()
        except (AttributeError, ImportError, ModuleNotFoundError):
            continue
        if value is not None:
            return value
    return None


def _from(module, attr):
    return lambda: getattr(__import__(module, fromlist=[attr]), attr)


# The restructure moved these off numbers_gate's private surface (and fixgate deleted
# numbers_gate/gate.py and records.py). Resolve each from whichever tree we run against so
# this gate works unchanged on the old deploy and on the current lean tree.
_NG_TABLE = _resolve(lambda: ng._table, _from("geodive.reports.numbers_gate.cells", "table"))
_NG_CELLS = _resolve(lambda: ng._cells, _from("geodive.reports.numbers_gate.cells", "cells"))
_READ_RECORDS = _resolve(lambda: ng.read_canonical_records,
                         _from("geodive.records", "read_canonical_records"))
for _n, _v in (("table", _NG_TABLE), ("cells", _NG_CELLS),
               ("read_canonical_records", _READ_RECORDS)):
    if _v is None:
        raise SystemExit("compare_gate: cannot resolve %s on this tree" % _n)

DISPLAY = 2
METRICS = ("reach", "r@1", "r@5", "r@10")


# ----------------------------------------------------------------------------- helpers
def _load(path):
    with open(path) as handle:
        return json.load(handle)


def _norm_metric(name):
    return str(name).strip().lower()


def _budget(value):
    """Budget key at 0.01 resolution: lean OTM records store requested_cap/20608*100 (1.499, 4.998,
    9.996, 39.999, 59.996) where the references store 1.5, 5.0, 10.0, 40.0, 60.0."""
    try:
        return round(float(value), 2)
    except (TypeError, ValueError):
        return str(value)


def _cells_of(table):
    """(arm, budget) -> {metric_lower: float} from a `table` mapping (arm -> budget -> cell)."""
    output = {}
    for (arm, budget), cell in _NG_CELLS(table).items():
        output[(str(arm), _budget(budget))] = {
            _norm_metric(k): float(v) for k, v in cell.items()
            if _norm_metric(k) in METRICS and isinstance(v, (int, float))
        }
    return output


def _classify(lean, ref):
    if round(lean, DISPLAY) == round(ref, DISPLAY):
        return "exact"
    if abs(round(lean, DISPLAY) - round(ref, DISPLAY)) <= 10 ** (-DISPLAY) + 1e-9:
        return "boundary"
    return "mismatch"


def _cell_gate(lean_cells, ref_cells, arm_map=None):
    """Compare every (arm, budget, metric) present on both sides; returns per-arm counts + details."""
    arm_map = arm_map or {}
    per_arm, details, compared = {}, [], 0
    for (arm, budget), ref in sorted(ref_cells.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        lean_arm = arm_map.get(arm, arm)
        lean = lean_cells.get((lean_arm, budget))
        if lean is None:
            continue
        for metric in METRICS:
            if metric in lean and metric in ref:
                compared += 1
                cls = _classify(lean[metric], ref[metric])
                counts = per_arm.setdefault(arm, {"exact": 0, "boundary": 0, "mismatch": 0})
                counts[cls] += 1
                if cls != "exact":
                    details.append({"arm": arm, "budget": budget, "metric": metric,
                                    "lean": lean[metric], "reference": ref[metric], "class": cls})
    ref_arms = sorted({a for a, _ in ref_cells})
    lean_arms = sorted({a for a, _ in lean_cells})
    return {"compared": compared, "per_arm": per_arm, "non_exact": details,
            "reference_arms": ref_arms, "lean_arms": lean_arms,
            "arms_without_counterpart": [a for a in ref_arms if arm_map.get(a, a) not in lean_arms]}


def _as_tuple(records):
    """ComparableRecords -> (arm, seed, query, budget, reached, rank, cap, tau) arrays."""
    if dataclasses.is_dataclass(records):
        return tuple(dataclasses.astuple(records))
    return tuple(records)


def _record_index(records, arms=None, seeds=None):
    arm, seed, query, budget, reached, rank = _as_tuple(records)[:6]
    arm = np.asarray(arm).astype(str)
    index = {}
    for i in range(len(arm)):
        if arms is not None and arm[i] not in arms:
            continue
        if seeds is not None and int(seed[i]) not in seeds:
            continue
        index[(int(seed[i]), int(query[i]), arm[i], _budget(budget[i]))] = (int(reached[i]), int(rank[i]))
    return index


def _record_gate(lean_index, ref_index):
    exact = mismatch = 0
    missing, examples = 0, []
    for key, ref_val in ref_index.items():
        lean_val = lean_index.get(key)
        if lean_val is None:
            missing += 1
            continue
        if lean_val == ref_val:
            exact += 1
        else:
            mismatch += 1
            if len(examples) < 10:
                examples.append({"key": list(key), "lean": lean_val, "reference": ref_val})
    return {"expected": len(ref_index), "exact": exact, "mismatch": mismatch, "missing": missing,
            "lean_rows_in_scope": len(lean_index), "examples": examples}


def _status(cells, records):
    bad = any(c["mismatch"] for c in cells["per_arm"].values()) or cells["arms_without_counterpart"]
    if records is not None and (records["mismatch"] or records["missing"]):
        bad = True
    return "fail" if bad else "pass"


def _emit(report, output):
    # NOTE: stdout is a SUMMARY, not the report. "cells" and "records" are elided here and
    # exist only in the --output artifact. Parsing this JSON as the full report is what
    # produced the false "pooled cells came back empty" claim in the 170413 gate write-up.
    shown = {k: v for k, v in report.items() if k not in ("cells", "records")}
    shown["_elided_from_stdout"] = ["cells", "records"]
    shown["_full_report"] = output or "(not written: no --output given)"
    print(json.dumps(shown, indent=1))
    # pooled can legitimately be {} (--cells subset with no lean summary); do not crash the
    # emit -- crashing here also skipped the --output write, losing the whole computed report.
    pooled = report.get("cells") or {}
    if pooled.get("per_arm"):
        for arm, counts in pooled["per_arm"].items():
            print("  cell arm %-24s exact=%d boundary=%d mismatch=%d" % (arm, counts["exact"], counts["boundary"], counts["mismatch"]))
        for item in pooled.get("non_exact", [])[:20]:
            print("   ", item)
    else:
        print("  pooled cells: not evaluated (%s)" % report.get("pooled_skipped_reason", "no pooled gate"))
    for name, cell in sorted((report.get("per_cell") or {}).items()):
        for arm, counts in sorted((cell.get("cells", {}).get("per_arm") or {}).items()):
            print("  %s cell arm %-22s exact=%d boundary=%d mismatch=%d"
                  % (name, arm, counts["exact"], counts["boundary"], counts["mismatch"]))
        for arm, rec in sorted((cell.get("records_per_arm") or {}).items()):
            print("  %s records arm %-19s expected=%d exact=%d mismatch=%d missing=%d"
                  % (name, arm, rec["expected"], rec["exact"], rec["mismatch"], rec["missing"]))
    if report.get("records"):
        r = report["records"]
        print("  records expected=%d exact=%d mismatch=%d missing=%d" % (r["expected"], r["exact"], r["mismatch"], r["missing"]))
        for item in r["examples"][:5]:
            print("   ", item)
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as handle:
            json.dump(report, handle, indent=1, sort_keys=True)
        print("wrote", output)
    print("STATUS", report["status"])
    return 0 if report["status"] == "pass" else 1


def _lean_records(path, legacy=False):
    return ng._reference_records(path) if legacy else ng._current_records(path)


# ----------------------------------------------------------------------------- modes
def mode_table(args):
    lean_cells = _cells_of(_NG_TABLE(_load(args.lean)))
    ref_cells = _cells_of(_NG_TABLE(_load(args.ref)))
    arm_map = dict(item.split("=", 1) for item in args.arm_map)
    cells = _cell_gate(lean_cells, ref_cells, arm_map)
    records = None
    if args.ref_records and args.lean_records:
        ref = ng._reference_records(args.ref_records)
        lean = _lean_records(args.lean_records, args.lean_legacy)
        ref_arms = set(np.asarray(_as_tuple(ref)[0]).astype(str))
        seeds = set(args.seeds) if args.seeds else None
        ref_index = _record_index(ref, arms=ref_arms, seeds=seeds)
        lean_index = _record_index(lean, arms={arm_map.get(a, a) for a in ref_arms}, seeds=seeds)
        if arm_map:
            ref_index = {(s, q, arm_map.get(a, a), b): v for (s, q, a, b), v in ref_index.items()}
        records = _record_gate(lean_index, ref_index)
    report = {"mode": "table", "lean": args.lean, "reference": args.ref, "seeds": args.seeds,
              "cells": cells, "records": records}
    report["status"] = _status(cells, records)
    return _emit(report, args.output)


def mode_tdm(args):
    verification = _load(args.ref)
    ref_fixed = ng._tdm_cells(verification)  # budget -> {reach, R@1, R@5, R@10} as percent_float64
    ref_cells = {("tdm", _budget(b)): {_norm_metric(k): float(v) for k, v in cell.items()} for b, cell in ref_fixed.items()}
    lean_cells = _cells_of(_NG_TABLE(_load(args.lean)))
    cells = _cell_gate(lean_cells, ref_cells)
    records = None
    if args.ref_records and args.lean_records:
        ref = ng._reference_records(args.ref_records)
        lean = _lean_records(args.lean_records, args.lean_legacy)
        ref_index = _record_index(ref, arms={"tdm"})
        lean_index = _record_index(lean, arms={"tdm"})
        records = _record_gate(lean_index, ref_index)
    report = {"mode": "tdm", "lean": args.lean, "reference": args.ref, "verdict_in_reference": verification.get("verdict"),
              "reference_budgets": sorted(ref_fixed), "cells": cells, "records": records}
    report["status"] = _status(cells, records)
    return _emit(report, args.output)


def _recompute_cells(seed, fold, query, pct, reached, rank, arm_label):
    """Per (budget) cells from raw rows: reach and R@k in percent, 2 decimals kept as float."""
    out = {}
    for b in sorted(set(_budget(p) for p in pct)):
        take = np.asarray([_budget(p) == b for p in pct])
        if not take.any():
            continue
        r = np.asarray(reached)[take].astype(bool)
        k = np.asarray(rank)[take]
        out[(arm_label, b)] = {"reach": 100.0 * r.mean(), "r@1": 100.0 * (r & (k <= 1)).mean(),
                               "r@5": 100.0 * (r & (k <= 5)).mean(), "r@10": 100.0 * (r & (k <= 10)).mean()}
    return out


def mode_rl_pointer(args):
    ref_dir = Path(args.ref)
    ninecell = _load(ref_dir / "ninecell_summary.json")
    pooled_ref = {}
    for arm, budgets in ninecell["aggregate_eval_recomputed"].items():
        for b, cell in budgets.items():
            pooled_ref[(arm, _budget(b))] = {_norm_metric(k): float(v) for k, v in cell.items() if _norm_metric(k) in METRICS}
    # 171429 died in artifact write-back, so the run's summary JSON was never produced while
    # its canonical records npz was written in full. The summary feeds ONLY the pooled
    # nine-cell aggregate, which --cells already excludes from the verdict; the per-cell and
    # record checks are recomputed from the records themselves. So allow the summary to be
    # absent under --cells, and say so in the report rather than inventing one.
    lean_missing = not Path(args.lean).exists()
    if lean_missing:
        if not getattr(args, "cells", None):
            raise SystemExit(
                "compare_gate: --lean %s does not exist; a summary is required unless "
                "--cells restricts the run (pooled aggregate is then skipped anyway)" % args.lean)
        lean_cells, pooled = {}, {}
    else:
        lean_summary = _load(args.lean)
        lean_cells = _cells_of(_NG_TABLE(lean_summary))
        pooled = _cell_gate(lean_cells, pooled_ref)
    per_cell, record_totals = {}, {"expected": 0, "exact": 0, "mismatch": 0, "missing": 0, "examples": [], "lean_rows_in_scope": 0}
    record_errors = []
    wanted = None
    if getattr(args, "cells", None):
        wanted = set()
        for token in str(args.cells).split(","):
            token = token.strip()
            if not token:
                continue
            m = re.fullmatch(r"s(\d)f(\d)", token)
            if not m:
                raise SystemExit(f"compare_gate: --cells: expected sSfF tokens, got {token!r}")
            wanted.add((int(m.group(1)), int(m.group(2))))
        if not wanted:
            raise SystemExit("compare_gate: --cells: empty subset")
    if args.lean_records:
        lean = _READ_RECORDS(args.lean_records)
        cols = lean.columns
        arms = np.asarray(lean.arms)[np.asarray(cols["arm"], dtype=np.int64)].astype(str)
        seed = np.asarray(cols["seed"], np.int64); fold = np.asarray(cols["fold"], np.int64)
        query = np.asarray(cols["query"], np.int64); pct = np.asarray(cols["budget_pct"], np.float64)
        reached = np.asarray(cols["reached"], np.int8); rank = np.asarray(cols["rank"], np.int64)
        for s in range(3):
            for f in range(3):
                if wanted is not None and (s, f) not in wanted:
                    continue
                name = f"cell_s{s}_f{f}"
                cell_json = _load(ref_dir / f"{name}.json")
                ref_cells = _cells_of(cell_json["table"])
                take = (seed == s) & (fold == f)
                lean_cell = {}
                for arm in sorted(set(arms[take])):
                    t = take & (arms == arm)
                    lean_cell.update(_recompute_cells(seed[t], fold[t], query[t], pct[t], reached[t], rank[t], arm))
                gate = _cell_gate(lean_cell, ref_cells)
                entry = {"cells": gate}
                npz_path = ref_dir / f"{name}.records.npz"
                if npz_path.exists():
                    with np.load(npz_path, allow_pickle=False) as z:
                        z_seed, z_fold = np.asarray(z["seed"], np.int64), np.asarray(z["fold"], np.int64)
                        z_query, z_pct = np.asarray(z["query"], np.int64), np.asarray(z["pct"], np.float64)
                        z_reached, z_rank = np.asarray(z["reached"], np.int8), np.asarray(z["rank"], np.int64)
                        z_files = set(z.files)
                        z_arm_col = np.asarray(z["arm"], np.int64) if "arm" in z_files else None
                        z_arms_raw = z["arms"] if "arms" in z_files else None
                    if "arm" not in z_files or "arms" not in z_files:
                        record_errors.append(
                            "%s: %s carries no arm/arms columns (has %s); refusing to infer "
                            "the arm by reach matching" % (name, npz_path.name, sorted(z_files)))
                        per_cell[name] = entry
                        continue
                    z_arms = [str(a) for a in _decode(z_arms_raw)]
                    entry["npz_arms"] = z_arms
                    lean_arms_here = sorted(set(arms[take]))
                    unresolved = [a for a in lean_arms_here if a not in z_arms]
                    entry["npz_arms_resolved"] = [a for a in lean_arms_here if a in z_arms]
                    entry["npz_arms_unresolved"] = unresolved
                    if unresolved:
                        record_errors.append(
                            "%s: lean arms %s have no counterpart in %s arms %s"
                            % (name, unresolved, npz_path.name, z_arms))
                        per_cell[name] = entry
                        continue
                    entry["records_per_arm"] = {}
                    for arm in entry["npz_arms_resolved"]:
                        ai = z_arms.index(arm)
                        zm = (z_arm_col == ai) & (z_fold == f)
                        ref_index = {(int(z_seed[i]), int(z_query[i]), arm, _budget(z_pct[i])):
                                     (int(z_reached[i]), int(z_rank[i])) for i in np.flatnonzero(zm)}
                        t = take & (arms == arm)
                        lean_index = {(int(seed[i]), int(query[i]), arm, _budget(pct[i])):
                                      (int(reached[i]), int(rank[i])) for i in np.flatnonzero(t)}
                        if not ref_index or not lean_index:
                            record_errors.append(
                                "%s/%s: empty record set (reference %d, lean %d)"
                                % (name, arm, len(ref_index), len(lean_index)))
                            continue
                        rec = _record_gate(lean_index, ref_index)
                        entry["records_per_arm"][arm] = rec
                        for k in ("expected", "exact", "mismatch", "missing", "lean_rows_in_scope"):
                            record_totals[k] += rec[k]
                        record_totals["examples"].extend(rec["examples"][:2])
                    entry["records"] = {k: sum(r[k] for r in entry["records_per_arm"].values())
                                        for k in ("expected", "exact", "mismatch",
                                                  "missing", "lean_rows_in_scope")}
                per_cell[name] = entry
    if args.lean_records and record_totals["expected"] == 0:
        record_errors.append(
            "record-level check compared 0 records; a verdict on cells alone is not a pass")
    report = {"mode": "rl_pointer", "lean": args.lean, "lean_summary_absent": lean_missing,
              "reference": str(ref_dir),
              "reference_total_h100_hours": ninecell.get("total_h100_hours"),
              "cells": pooled, "per_cell": per_cell, "records": record_totals if args.lean_records else None,
              "record_errors": record_errors,
              "cells_selected": sorted(f"s{s}f{f}" for s, f in wanted) if wanted else "all"}
    if wanted:
        report["pooled_skipped_reason"] = (
            "cells.* compares the lean run against ninecell_summary.json, a nine-cell "
            "aggregate; a subset run cannot match it and the pooled result is excluded "
            "from the verdict")
    pooled_bad = False if wanted else (_status(pooled, report["records"]) == "fail")
    bad = pooled_bad or bool(record_errors) or any(
        c["cells"]["arms_without_counterpart"] or any(v["mismatch"] for v in c["cells"]["per_arm"].values()) for c in per_cell.values())
    report["status"] = "fail" if bad else "pass"
    for msg in record_errors:
        print("RECORD_CHECK_ERROR", msg, file=sys.stderr)
    return _emit(report, args.output)


def _decode(values):
    values = np.asarray(values)
    if values.dtype.kind in ("S", "U", "O"):
        return np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in values])
    return values


def mode_beam(args):
    with np.load(args.ref, allow_pickle=False) as z:
        files = list(z.files)
        data = {k: np.asarray(z[k]) for k in files}
    print("reference files:", files)
    names = _decode(data.get("priorities", np.asarray([])))
    print("priorities names:", names.tolist() if names.size < 50 else names[:50].tolist())
    for col in ("prio", "trav", "width", "seed"):
        if col in data:
            vals, counts = np.unique(_decode(data[col]), return_counts=True)
            print("  %-6s unique: %s" % (col, dict(zip(vals.tolist(), counts.tolist()))))
    lean = _READ_RECORDS(args.lean_records)
    cols = lean.columns
    arms = np.asarray(lean.arms)[np.asarray(cols["arm"], dtype=np.int64)].astype(str)
    seed = np.asarray(cols["seed"], np.int64); query = np.asarray(cols["query"], np.int64)
    reached = np.asarray(cols["reached"], np.int8); rank = np.asarray(cols["rank"], np.int64)
    cap = np.asarray(cols["realized_cap"], np.int64)
    print("lean arms:", sorted(set(arms)))
    per_arm, comparisons, not_configured = {}, [], []
    prio = _decode(data["prio"]) if "prio" in data else None
    if prio is not None and prio.dtype.kind not in ("U", "S") and names.size:
        prio = names[prio.astype(np.int64)]
    trav = _decode(data["trav"]) if "trav" in data else None
    width = data["width"] if "width" in data else None
    rseed = data["seed"] if "seed" in data else np.zeros(len(data["query"]), np.int64)
    rq, rr, rk = data["query"], data["reached"], data["rank"]
    lean_arm_set = set(arms.tolist())
    # Reference layout seen on 2026-09-02 (tdm_adopt_v2/r2/beam/ambient111.records.npz): priorities ['tdm'],
    # prio int index into priorities, trav {'beam','bestfirst'}, width {16,32,64,128,256,512}, seed {0,1,2},
    # enc = realized cap. Lean mechanisms.paper runs beam_widths [16,64,128,512] as arms beam_w{W} and
    # beam_w{W}_bestfirst; reference widths absent from the lean config are reported, not failed.
    if prio is None or trav is None or width is None:
        print("beam reference lacks prio/trav/width columns; no automatic comparison")
    else:
        tdm_mask = np.asarray([str(p).lower().startswith("tdm") for p in prio])
        for w in sorted(set(width.tolist())):
            for t in sorted(set(trav.tolist())):
                arm_guess = f"beam_w{int(w)}" + ("_bestfirst" if "best" in str(t).lower() or "first" in str(t).lower() else "")
                if arm_guess not in lean_arm_set:
                    not_configured.append(arm_guess)
                    continue
                for s in sorted(set(rseed.tolist())):
                    sel = tdm_mask & (width == w) & (trav == t) & (rseed == s)
                    if not sel.any():
                        continue
                    ref_index = {(int(s), int(rq[i]), arm_guess, "beam"): (int(rr[i]), int(rk[i])) for i in np.flatnonzero(sel)}
                    lsel = (arms == arm_guess) & (seed == s)
                    if not lsel.any():
                        continue
                    lean_index = {(int(s), int(query[i]), arm_guess, "beam"): (int(reached[i]), int(rank[i])) for i in np.flatnonzero(lsel)}
                    rec = _record_gate(lean_index, ref_index)
                    counts = per_arm.setdefault(arm_guess, {"exact": 0, "boundary": 0, "mismatch": 0})
                    counts["exact"] += rec["exact"]; counts["mismatch"] += rec["mismatch"] + rec["missing"]
                    comparisons.append({"width": int(w), "trav": str(t), "seed": int(s), "lean_arm": arm_guess,
                                        "reference_reach": float(100.0 * rr[sel].mean()),
                                        "lean_reach": float(100.0 * reached[lsel].mean()),
                                        "records": {k: rec[k] for k in ("expected", "exact", "mismatch", "missing")}})
    cells = {"compared": len(comparisons), "per_arm": per_arm, "non_exact": [c for c in comparisons if c["records"]["mismatch"] or c["records"]["missing"]],
             "reference_arms": sorted(per_arm), "lean_arms": sorted(lean_arm_set), "arms_without_counterpart": []}
    report = {"mode": "beam", "lean": args.lean, "reference": args.ref, "comparisons": comparisons, "cells": cells, "records": None,
              "reference_widths_not_in_lean_config": sorted(set(not_configured)),
              "note": "record-level comparison per (width, traversal, seed); reference widths absent from the lean beam_widths are listed, not failed"}
    report["status"] = _status(cells, None)
    return _emit(report, args.output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=["table", "tdm", "rl_pointer", "beam"])
    parser.add_argument("--lean", required=True, help="lean compare summary JSON")
    parser.add_argument("--lean-records", default=None, help="lean canonical records npz")
    parser.add_argument("--lean-legacy", action="store_true", help="read --lean-records with the legacy reader (self-test only)")
    parser.add_argument("--ref", required=True, help="reference summary JSON, verification JSON, rl_pointer directory, or beam npz")
    parser.add_argument("--ref-records", default=None, help="reference legacy records npz (table/tdm modes)")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="restrict the record gate to these seeds")
    parser.add_argument("--cells", default=None,
                        help="rl_pointer only: comma-separated sSfF subset, e.g. s0f0. "
                             "Restricts the per-cell loop and SKIPS the pooled aggregate, "
                             "which is a nine-cell figure and is not comparable to a subset.")
    parser.add_argument("--arm-map", nargs="*", default=[], help="reference_arm=lean_arm renames")
    parser.add_argument("--output", default=None, help="gate JSON path")
    args = parser.parse_args(argv)
    return {"table": mode_table, "tdm": mode_tdm, "rl_pointer": mode_rl_pointer, "beam": mode_beam}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())

# Gate: 171429 rl_onecell s0f0 — record half against the surviving npz

Read-only. No submissions. Both partial artifacts kept.

## What was gated

Job 171429 (`geodive_rl_onecell`) FAILED at 02:21:47, ExitCode 1:0, in artifact
write-back (`geodive/io.py:57 load_torch_artifact`, `Float32DType` not in the
safe-load allowlist). The compute had already finished, so:

| artifact | bytes | state |
|---|---|---|
| `/projects/bdbk/hiqbal/geodive_results/compare/rl_pointer.onecell_s0f0.records.npz` | 27,294,418 | complete, gated below |
| `/projects/bdbk/hiqbal/geodive_results/compare/rl_pointer.onecell_s0f0.checkpoint.pt` | 2,838,241 | loadable, kept |
| `rl_pointer.onecell_s0f0.json` (summary) | — | never written |

Reference: `/projects/bdbk/hiqbal/geodive_data/references/compare/rl_pointer_v4`
(`cell_s0_f0.json`, `cell_s0_f0.records.npz`, 89,021,592 B, Aug 24 01:23) —
the same published reference used for 170413.

Gate command (deploy tree `/projects/bdbk/hiqbal/geodive_lean_rlcheck`):

    uv run --locked --no-sync python slurm_logs/compare_gate.py \
      --mode rl_pointer --cells s0f0 \
      --lean    $C/rl_pointer.onecell_s0f0.json \
      --lean-records $C/rl_pointer.onecell_s0f0.records.npz \
      --ref     $R \
      --output  $C/rl_pointer.onecell_s0f0.gate.json

Report artifact: `/projects/bdbk/hiqbal/geodive_results/compare/rl_pointer.onecell_s0f0.gate.json` (6,517 B).

Two gate patches were needed and are deployed:
1. `--lean` may now be absent when `--cells` is given. The summary feeds ONLY the
   pooled nine-cell aggregate, which `--cells` already excludes from the verdict;
   the per-cell and record checks recompute from the records themselves. The
   report stamps `"lean_summary_absent": true` rather than inventing a summary.
2. `_emit` no longer assumes `report["cells"]["per_arm"]` exists. It crashed on the
   empty pooled dict *before* the `--output` write, which silently discarded the
   entire computed report — the same class of defect as the elided-stdout bug.
   `_emit` now also prints the per-cell and per-arm record lines.

## Numbers

Records compared: **11,436**  exact **11,192**  mismatch **244**  missing **0**
(`lean_rows_in_scope` 11,436 — the full one-cell population, nothing skipped).

Per-arm split:

| arm | expected | exact | mismatch |
|---|---|---|---|
| `rl_pointer_bc`   | 5,718 | 5,474 | **244** |
| `rl_pointer_ctrl` | 5,718 | 5,718 | **0** |

Against 170413 on the old code, same 11,436 s0f0 records:

| arm | 170413 mismatch | 171429 mismatch | change |
|---|---|---|---|
| `rl_pointer_bc`   | 419 | 244 | -175  (-41.8%) |
| `rl_pointer_ctrl` | 183 | **0** | -183  (eliminated) |
| total             | 602 | 244 | -358  (-59.5%) |

Cell metrics for s0f0 (recomputed from the lean records vs `cell_s0_f0.json`):
`rl_pointer_ctrl` **12 of 12 exact**; `rl_pointer_bc` 0 of 12, all mismatched.
Largest gap is bc reach at the 25% budget: lean 76.0756 vs reference 78.8562
(-2.78 pp); at 5% it is 48.5310 vs 49.1081 (-0.58 pp).

## Character of the residual 244

- By budget: 5% -> 69, 10% -> 80, 25% -> 95. The count grows with budget, i.e. with
  rollout length — consistent with a divergence that accumulates along the
  trajectory rather than a fixed offset.
- 221 of 244 are `reached` flips; only 23 are rank-only disagreements with
  `reached` agreeing.
- Flips go in BOTH directions (e.g. `(0,16,bc,25%)` lean reached rank 1 where the
  reference did not reach; `(0,131,bc,10%)` the reference reached rank 4 where lean
  did not). Not a one-sided threshold shift.
- 230 distinct queries affected out of 1,906 in the arm (12.1%); 244 of 5,718 rows (4.27%).
- Exact-V* ties are NOT the explanation: the checkpoint records
  `exact_vstar_ties.prevalence = 2.185e-05`, 4 tied prefix states of 183,072,
  three orders of magnitude below the 4.27% mismatch rate.

## Verdict

**FAIL — the port is not proven; the record level still differs.** Mismatch count is
244, not 0, so a rerun is still required at the record level for the pointer arm.

But the failure is now cleanly localised, which the 170413 result was not:
`rl_pointer_ctrl` reproduces the published records **exactly**, 5,718 of 5,718, and
all 12 of its cell metrics are exact. The fixrl port fully fixed the control arm and
roughly halved the pointer arm. Everything that remains lives in the BC pointer
rollout, grows with rollout length, and is not a tie-breaking artifact.

The head bit-identity half has no input: the summary JSON was never written. The
checkpoint does survive and carries `cells.s0f0` with `variance_head`, `pointer`,
`pointwise`, `scaler`, `splits`, `exact_vstar_ties`, but its head-fit scalars are not
in the shape `rl_onecell_check.py` compares (that reads the summary). The repeat run
after fixio lands will supply it.

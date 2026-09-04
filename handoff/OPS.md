# Marshal II — ops handoff (2026-09-03, Mac clock ~22:25)

All monitors stopped. Nothing running, nothing submitted, no pending ssh.

## Cluster state — queue EMPTY on the last poll (no rows); all three slots free

- **171323 `geodive_rerank4` TIMEOUT 08:00:01, ExitCode 0:0.** Hit the wall clock having
  printed only the two opening stage lines; diagnosis is another agent's. Evidence found
  since: fixmaxsim (`d707217`) projects the canonical rerank at 20-30 min on an H100,
  ~16-24x faster — a performance defect, not an undersized wall clock.
- **171429 `geodive_rl_onecell` FAILED 02:21:47, ExitCode 1:0.** Compute finished; died in
  artifact write-back at `geodive/io.py:57 load_torch_artifact` (`Float32DType` outside the
  safe-load allowlist), since fixed by fixio. The 1:0 confirms the hardened
  `set -euo pipefail` + `${PIPESTATUS[0]}` launcher propagates failures, unlike 170413's
  masked `COMPLETED 0:0`.

## Surviving one-cell artifacts (kept; nothing deleted)

In `/projects/bdbk/hiqbal/geodive_results/compare/`, all named `rl_pointer.onecell_s0f0.*`:
`.records.npz` 27,294,418 B, `.checkpoint.pt` 2,838,241 B, `.gate.json` 6,517 B. The `.json`
summary was never written.

The npz is complete and was gated: 11,436 compared / 11,192 exact / **244 mismatch** / 0
missing. `rl_pointer_ctrl` 5,718 of 5,718 exact, 12/12 cell metrics exact; all 244 are
`rl_pointer_bc`. Against 170413's 602 on the same records: bc 419->244, ctrl 183->0.
Write-up: `scratchpad/build/gate_171429_onecell.md`. A repeat run cannot change these
numbers (171429 already ran merged fixrl code); it only recovers the summary for the head
bit-identity check.

## Where my tools live

- `scratchpad/build/guard/compare_prep/compare_gate.py` (26,426 B), also deployed at
  `/projects/bdbk/hiqbal/geodive_lean_rlcheck/slurm_logs/`. Fixed to use the npz's own
  arm/arms columns instead of inferring by reach and fail loudly when unresolvable; refuse
  to pass with zero records compared; `--cells sSfF` subset skipping the pooled nine-cell
  aggregate; `--lean` may be absent under `--cells`; `_emit` no longer KeyErrors on an empty
  pooled dict *before* the `--output` write.
- `scratchpad/build/guard/rerank_final/rerank_final5.sbatch` — prepared, NOT deployed, NOT
  submitted. `--time=14:00:00`, `PYTHONUNBUFFERED=1`, deploy
  `/projects/bdbk/hiqbal/geodive_lean_b8ef9c6`, hard `DEPLOY_COMMIT b8ef9c6*` assertion,
  per-stage START/OK lines with elapsed minutes.
- `scratchpad/build/guard/rerank_final/DEPLOY_COMMANDS.md` — clone / stamp / `uv sync
  --locked` / sidecar-copy / scp steps. Full running board: `guard/STATUS.md`.

## Two preconditions before any rerank resubmit

1. The three `slurm_logs/` sidecars are mine, not in the repo, so a fresh deploy must have
   them copied in (copies in `guard/rerank_final/`). `make_b1_config.py` loads `--src` from
   the deploy tree, so it inherits the fresh schema and only sets `output`, `visited_batch`,
   `arms`, `budget_pcts`, `candidate_universes` and pops `adaptive_records`; it breaks only
   if the new validator renamed or retyped one of those six. Dry-run the generated
   `rerank_b1.yaml` through the new validator first, or stage 4 of 5 dies after stage 1.
2. Nothing yet establishes that stage 1 fits in 14 h. The 171323 diagnosis should land first,
   and `d707217` should be merged — it is what makes the stage fast.

## Lesson to carry forward

A worker's own "no commits" claim carries no information. fix1c_resume reported "no commits"
with `f0da1a4` committed 4 s **before** its `.done`; fixmaxsim reported "No cluster access,
commits, tags, or pushes" with `d707217` committed 15 s **after** its `.done`. The summary is
written around, not after, the final commit, in either order. `git log` and `git reflog` are
the only authority on what a worker actually did.

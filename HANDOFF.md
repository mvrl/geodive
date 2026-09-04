# GeoDIVE repo cleanup — handoff

Written 2026-09-03 22:35 CDT. Everything below is verified state, not plan.
All background workers, monitors and agents were stopped at handoff time.

---

## 1. Where things are

| Thing | State |
|---|---|
| `github.com/mvrl/geodive` branch `lean` | `f2fbc52` — full dev tree, all tests |
| `github.com/mvrl/geodive` branch `main` | `b7d6969` — stripped shareable tree, built from lean `21f2820` (**stale by 8 commits**) |
| `~/grad/geodive_lean` | worktree of the shared boundeo repo, on `geodive_lean` = `f2fbc52`, clean, remote `geodive` |
| `~/grad/geodive_submitted` | separate git repo, clone of `mvrl/geodive` `main` |
| `~/grad/boundeo_dan` | **READ-ONLY** reference data + the original implementation. Never write here. |
| Cluster queue | empty. Nothing of ours is running. |
| Local workers | none. All codex workers, monitors and agents stopped. |

`lean` at `f2fbc52`: fast suite **547 passed / 42 skipped**, submitted gate
`62 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags`,
`git status --porcelain paper/artifacts` empty.

**First thing to do:** regenerate `main` from `f2fbc52` (see §5), because the
public branch is missing the last eight commits.

---

## 2. What was done tonight

Eleven fix branches, all merged into `lean` and pushed. Each was produced by a
codex worker from a verified audit finding, then verified against the full
suite, the reference suite and the publication gate before merge.

- **Fail-fast everywhere an audit confirmed a silent fallback**: comparison
  runners, rerank arms, figure scoring, tree lookups, config coercion, adapters,
  caches, bundles, caption data.
- **Every resolved config value stated once, in YAML.** Dead fields removed
  (`arm_spec`, `ordering`, `frozen_backbone`, `required_checks`, verify
  `profile`), ZoomEye engine values derived from the preset, defaults surfaced
  out of Python into the recipes.
- **Bring-your-own-data**: cache recipes declare `num_queries`, `seed`,
  `min_pixel_area`, `gallery_size`, `tile_px`, `tag_vocab`; tiles are validated
  against `tile_px`; a gallery with no parent tiles is rejected before encoding;
  categories are disabled only by an explicit `tag_vocab: null`.
- **Packaging**: extras folded into core deps, so `uv sync --locked` then
  `uv run --locked` is the whole surface. Unused deps dropped.
- **Docs**: root README has a table of contents, a layout map naming all eleven
  scripts, a "where the method lives" section, a paper-id to config map, the
  offline smoke chain, and an external-inputs section.
- **Dead caption-generation surface deleted** (the shipped loader refused it),
  with a provenance note pointing at the `mvrl/boundeo` archive tags.
- **Publication gate**: camera-ready allowlists replaced by frozen reference
  tables and ledgers; the 600-line/60-line lint moved out of the gate into
  `tests/unit/test_module_size.py`.
- **Artifact round-trip**: the safe-load allowlist named one NumPy dtype class,
  so writing any float32 payload failed its own validation. Fixed, plus a
  pre-compute serialization check.
- **Rerank performance**: the MaxSim gallery is now resident on the GPU in fp16
  instead of being re-read from an 8.27 GB memmap per candidate. Scores and
  ranks proven bit-identical.

The per-worker reports lived in a session scratchpad that is now gone, so the material that matters is
copied into `handoff/` in this repo (stripped from shareable trees):

| File | What it is |
|---|---|
| `handoff/NEXT_TASK_reorg.md` | the ready-to-run brief for the next task (§3) |
| `handoff/OPS.md` | cluster state, surviving artifacts, prepared resubmit |
| `handoff/rl_onecell_gate.md` | the RL gate result behind §4a |
| `handoff/rerank_timeout_diagnosis.md` | why the rerank took 8 hours (§4b) |
| `handoff/DECISIONS.md` | the full decision log, rulings 1–170 |
| `handoff/review_*.md` | the three cold-reader reviews of the shareable tree |
| `handoff/cluster_scripts/` | prepared sbatch, deploy steps, fixed gate script |
| `handoff/run_codex_worker.sh` | the launcher used for every fix worker tonight |

---

## 3. The next task, already specified

**The layout reorganization and the two vocabulary renames.** The user chose
these explicitly. A complete brief is written and ready to run:
`handoff/NEXT_TASK_reorg.md`.

It covers: config modules into their packages, `descent` and `rerank` become
packages, `eval/` → `run/`, `geodive/reports/` → `geodive/publication/`,
`paper/artifacts/` → `paper/submitted/`, `ArmSpec` → `ComparisonSpec`, and the
descent config key `arms:` → `policies:`. Nothing may change behaviour; every
file under the renamed snapshot directory must be byte-identical.

One deviation from the reviewer's proposal, flagged to the user and not yet
objected to: the proposal said `geodive/paper/`, which would sit beside the
top-level `paper/` meaning something different, so the brief specifies
`geodive/publication/`.

Because it touches nearly every file, run it **alone**, with no other worker
active, off a clean `lean`.

---

## 4. Open items

**a. The RL pointer residual — the one real unknown.**
A one-cell rerun was gated against the published records:

| arm | records | exact | mismatch |
|---|---:|---:|---:|
| `rl_pointer_ctrl` | 5,718 | 5,718 | **0** |
| `rl_pointer_bc` | 5,718 | 5,474 | **244** |

The control arm reproducing exactly proves the shared data and evaluation path
is correct; the residual is inside behaviour-cloning training or the pointer
model. Mismatches grow with budget (69/80/95 at 5/10/25 percent), 221 of 244 are
`reached` flips in both directions, ties ruled out at 2.185e-05.
A diagnosis agent was **stopped mid-flight** with the note "Strong signal found.
Let me run the decisive cross-implementation test on CPU." Its analysis file was
never written. **Relaunch it**; the brief is recoverable from this file's §4 and
the gate report `handoff/rl_onecell_gate.md`.
Compare `geodive/comparisons/rl_pointer/` against
`~/grad/boundeo_dan/scripts/rl_pointer/` looking at initialization order and RNG
consumption, dropout at train versus eval, batch/microbatch gradient weighting,
optimizer step order, epoch selection, and pointer-logit tie-breaking.
Published numbers are **not** at risk: the paper's values come from the tracked
reference `results_pull/rl_pointer_v4`, which is unchanged and still verifies.

**b. The canonical rerank has never been re-run to completion on the lean code.**
Job 171323 hit its 8-hour wall clock; the identical work took 8h01m before. With
the GPU-residency fix merged it should take 20–30 minutes, but that is a
**projection from a 1.07× local benchmark, not a measurement**. A prepared
sbatch with `--time=14:00:00` and `PYTHONUNBUFFERED=1` is at
`handoff/cluster_scripts/rerank_final5.sbatch` with `DEPLOY_COMMANDS.md` beside
it, along with the fixed `compare_gate.py` and the one-cell scripts. None of
these are part of the repository's own run surface; they are operator scripts
kept so the next session does not rebuild them. Deploy from `f2fbc52` or later, not from the
stale cluster tree at `ac39896` whose YAML the current validator rejects.
Two preconditions the ops agent flagged: three `slurm_logs/` sidecar scripts are
not in the repo and must be copied into a fresh deploy, and the generated
`rerank_b1.yaml` should be dry-run before the expensive stage.

**c. Deferred, with the user aware:** the camera-ready branch was never cut
(`main` and `lean` only), and no long reruns were done. The user's words:
readability first, "we can do camera ready and full number recreation
(especially of the super long expts) later or continually run them".

**d. External files with no home.** The released adapter checkpoint
(1,212,697,188 bytes, sha256
`767a96ad0f6ea817d0ba6e08f73812c143cb35d01a33dcef39aeaa9f053f45f6`) and the
artifact/reference bundle are required but unhosted. The README says to request
them from the authors. The user has not chosen a host; Hugging Face Hub under
`mvrl` was recommended.

---

## 5. How to do the routine things

Regenerate and push `main` after any `lean` change:

```bash
cd ~/grad/geodive_lean && sha=$(git rev-parse HEAD) && D=/tmp/share_$$ && \
uv run --locked --no-sync python tools/make_shareable.py "$D" && \
cd ~/grad/geodive_submitted && git rm -rq . && rsync -a --exclude .git "$D/" ./ && \
git add -A && git commit -m "Shareable tree from lean $sha" && git push origin main && rm -rf "$D"
```

Verify a tree before pushing anything:

```bash
cd ~/grad/geodive_lean && uv run --locked --no-sync pytest -q -p no:randomly
```

```bash
cd ~/grad/geodive_lean && GEODIVE_DATA_ROOT=$(mktemp -d) GEODIVE_RESULTS_ROOT="$PWD" uv run --locked --no-sync python paper/verify.py --config paper/configs/verify.yaml --output $(mktemp -d)/gate.json
```

Run a codex fix worker (the pattern used all night — **must** be backgrounded
with `nohup`; a foreground launch is killed by the tool timeout):

```bash
nohup handoff/run_codex_worker.sh <worktree-path> <brief.md> >| /tmp/<stem>.launcher.out 2>&1 &
```

---

## 6. Rules that must not be broken

- **Cluster access only via `ssh -o BatchMode=yes tgi`.** Never `tgi1` or
  `tgi2`; each fires a two-factor push at the user. Never `scancel` a running
  job. At most three concurrent self-launched jobs.
- **Never `pip install` or `uv pip`** into any environment. `uv sync --locked`
  and `uv run --locked --no-sync` only.
- **`~/grad/boundeo_dan` is read-only.** It is reference data and the original
  implementation. Several paper edits were lost there historically.
- **Nothing under `paper/artifacts/` (soon `paper/submitted/`) may change**
  except by an explicit, disclosed ruling. Both gate profiles must pass.
- **Never trust a worker's own summary about its side effects.** Two workers
  tonight reported "no commits" while having committed. `git log` is the only
  authority. Verify diffs and suite counts yourself before merging.
- **Disk is tight** (~11 GiB free). Never copy the repository. Delete scratch
  trees and their `.venv` when done. A `uv` venv is hardlinked, so deleting one
  frees nothing.
- **Single runs are provisional.** Agent-reported numbers must be re-derived
  from artifacts before they are quoted anywhere.
- Commit and push only what the user asked for. Tonight's pushes to
  `mvrl/geodive` were explicitly authorized ("push when ready").

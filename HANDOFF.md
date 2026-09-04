# GeoDIVE repo cleanup — handoff

Updated 2026-09-04 midday CDT. Everything below is verified state, not plan,
except where a paragraph says a worker is still running.

---

## 1. Where things are

| Thing | State |
|---|---|
| `github.com/mvrl/geodive` branch `lean` | `71e0d73` — full dev tree, all tests. **Local is ahead (reorg, fix chain, handoff), not pushed.** |
| `github.com/mvrl/geodive` branch `main` | `b7d6969` — stripped shareable tree, built from lean `21f2820` (**stale**); the regenerated tree `26954ab` (from lean `a39034b`) is committed in the local clone and **not pushed** |
| `~/grad/geodive_lean` | worktree of the shared boundeo repo, on `geodive_lean` (HEAD = this file's commit; code state `a39034b`), clean, remote `geodive` |
| `~/grad/geodive_submitted` | separate git repo, clone of `mvrl/geodive` `main`, at `26954ab` = shareable tree from lean `a39034b` (283 files, no machine paths, seeded gate passes inside), clean, two commits ahead of the remote |
| `~/grad/boundeo_dan` | **READ-ONLY** reference data + the original implementation. Never write here. |
| Cluster queue | nothing of ours running |

`lean` at `a39034b` (code state), verified in this checkout: fast suite **561 passed / 42 skipped**;
full reference suite (both `GEODIVE_REFERENCE_ROOT=~/grad/boundeo_dan` and
`GEODIVE_TEXT_REFERENCE_ROOT=~/grad/boundeo_dan/results_pull/text_probe_dan`)
**602 passed / 1 skipped** at `a39034b`;
submitted gate `62 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags`;
camera-ready gate `154 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags`;
all 70 files of the tracked snapshot byte-identical to their pre-reorg hashes;
both shareable profiles build; the submitted build contains no machine paths and
passes its own seeded gate after `uv sync --locked`.

**Pushing anything needs the user's explicit go-ahead in the current session.**

---

## 2. What was done

### Layout reorganization and the two vocabulary renames (done, merged)

Commits `b2cdc1f`, `ccfa31b`, `fbe7282`, `e4b64ef`, `a526d28` on `lean`
(`ed28c4a..a526d28`, 260 files, no behaviour change). Reports:
`handoff/reorg_report.md`, `handoff/reorg_snapshot_move_report.md`.

| Before | After |
|---|---|
| `eval/` | `run/` |
| `geodive/reports/` (+ `verify.py` folded into `verification.py`) | `geodive/publication/` |
| `geodive/{descent,search,descent_config,descent_runner}.py` | `geodive/descent/{core,search,config,runner}.py` |
| `geodive/{rerank,maxsim,rerank_config,rerank_runner}.py` | `geodive/rerank/{core,maxsim,config,runner}.py` |
| `geodive/{cache,fit,train,compare,qualitative,report}_config.py` | `geodive/{cache,bounds,adapter,comparisons,qualitative,publication}/config.py` |
| `geodive/figure_config.py`, `geodive/figure_compare.py` | `geodive/publication/…` |
| `geodive/comparisons/common.py` | `geodive/comparisons/spec.py` (helpers into `records.py`) |
| `envs/zoomeye/`, `envs/geodive.env.example` | `zoomeye_runtime/`, `.env.example` |
| `paper/artifacts/` (tracked snapshot) | `paper/submitted/`; `paper/artifacts` is now only the results-root-relative output name and is ignored in the checkout |
| `ArmSpec`, `ARM_SPECS`, `get_arm_spec` | `ComparisonSpec`, `COMPARISON_SPECS`, `get_comparison_spec` |
| descent YAML `arms:`, `baseline_arm` | `policies:`, `baseline_policy` |

Kept on purpose: the records npz column `arm`, the result-JSON fields
`config.arms` / `arm_spec`, and every `results:paper/artifacts/...` string inside
the snapshot (they name where a producer writes below a results root). The
resolved-config fixture changed only by those key names and the directory
prefix, verified as data. `tests/unit/test_manifest.py` maps the snapshot's
unchanged `eval/` producer prefix to `run/` for its existence check.

The snapshot move had stalled once on a recipe error, not a design problem:
seeding a scratch directory and using it as **both** `GEODIVE_DATA_ROOT` and
`GEODIVE_RESULTS_ROOT` makes the gate treat the seed as a mounted reference
bundle and fail `identities`. The recipe in §4 uses an empty data root and a
separately seeded results root.

### Cold review, synthesis, and the mechanical fix chain (done, merged)

Thirteen review lenses (three triage readers over the earlier reviews, ten fresh
cold readers) produced 320 findings; deduplication left 198, adversarial
verification of the 140 structural and confusing ones confirmed 95 (38 mechanical,
57 owner decisions) and rejected 45; 58 polish leads stayed unverified.
Synthesis: `handoff/review_synthesis.md` (status of every earlier review item,
the A/B split, the rejected list, and the 42 owner questions with options and a
recommendation each). The 38 mechanical findings landed as four commits
`5d96c5d`, `4c27ff0`, `56e1b7a`, `a39034b` (57 files, documentation, aliases,
explicit config defaults, one new validated key with a null default, test
isolation); details and verification in `handoff/fix_chain_report.md`. The owner
decisions are `handoff/owner_questions.md`.

### The RL pointer residual (diagnosed; decision pending)

Full report: `handoff/rl_residual_diagnosis.md` (gate behind it:
`handoff/rl_onecell_gate.md`). Verdict (c): **not reproducible on CPU; no defect
in the lean port is demonstrated.** Evidence: the published
`cell_s0_f0.persistence/bc_policy.state_dict.pt` loads into the lean classes with
an identity name mapping, and the lean CPU rollout reproduces 3,450/3,450
published `(reached, rank)` records on test queries 0–1149 (the remaining 756
queries were not run under the CPU budget); the original and lean trainers,
given identical demonstrations, initial weights and data order on CPU, stay
bit-identical in all 23 tensors after each of 27 epochs and select the same
epoch 22. The 244-record cluster residual therefore comes from the CUDA path
(GEMM reduction order, ragged frontier mean/max, dropout stream), which neither
implementation pins; the pointer amplifies it through iterative decisions while
the static control does not. Neither trainer records determinism or TF32 flags.
The settling test needs one GPU worker and is described in the report's last
section. The published numbers come from the tracked reference and are not at
risk.

### Earlier (previous session)

Eleven fix branches merged into `lean`: fail-fast paths, YAML-stated config
values, bring-your-own-data cache keys, packaging folded into core deps, README
map and smoke chain, dead caption surface removed, frozen camera-ready
references, artifact round-trip fix, GPU-resident MaxSim gallery. Decision log:
`handoff/DECISIONS.md` (rulings 1–170).

---

## 3. Open items

**a. Review synthesis and fix chain: done.** Everything mechanical is merged;
everything else is a numbered owner question in `handoff/owner_questions.md`.
The 58 unverified polish leads (synthesis, Coverage section) were never checked
and are candidates for a later cold pass, not work to schedule blind.

**b. Owner decisions never ruled on** (ask, do not do; the complete list with options and recommendations is `handoff/owner_questions.md`): descent `preset` key
semantics and the `dataset` field it yields; the `zoomeye_bNN` depth-bias policy
names colliding with the ZoomEye MLLM baseline; the head class codenames
`M1cModule` and `RungModule`; per-config `run_id`; the `s74` suffix; deleting or
keeping the byte-identical `reference_tables` / `reference_ledgers` copies (the
gate compares against them, ruling: keep so far); whether `HANDOFF.md` and
`handoff/` stay tracked in `lean`; how to host the released checkpoint
(1,212,697,188 bytes, sha256 `767a96ad0f6ea817d0ba6e08f73812c143cb35d01a33dcef39aeaa9f053f45f6`)
and the artifact/reference bundle (Hugging Face Hub under `mvrl` was recommended);
whether to document the RL residual as a CUDA reproducibility limitation or adopt
a deterministic-CUDA protocol and retrain.

**c. The canonical rerank has never been re-run to completion on the lean code.**
Job 171323 hit its 8-hour wall clock before the GPU-residency fix. Prepared
sbatch and deploy notes: `handoff/cluster_scripts/` with `DEPLOY_COMMANDS.md`;
deploy from `a526d28` or later (the run surface is now `run/<stage>.py`). Three
`slurm_logs/` sidecar scripts are not in the repo and must be copied into a
fresh deploy; dry-run the generated `rerank_b1.yaml` before the expensive stage.

**d. Deferred, with the user aware:** the camera-ready branch was never cut
(`main` and `lean` only); no long reruns were done ("readability first").

---

## 4. How to do the routine things

Verify a tree (fast suite, then the seeded submitted gate; `paper/submitted` is
the tracked snapshot, the results root must be seeded from it and the data root
must be a separate empty directory):

```bash
cd ~/grad/geodive_lean && uv run --locked --no-sync pytest -q -p no:randomly
```

```bash
cd ~/grad/geodive_lean && paper_data="$(mktemp -d)" && paper_results="$(mktemp -d)" && mkdir -p "$paper_results/paper" && cp -R paper/submitted "$paper_results/paper/artifacts" && GEODIVE_DATA_ROOT="$paper_data" GEODIVE_RESULTS_ROOT="$paper_results" uv run --locked --no-sync python paper/verify.py --config paper/configs/verify.yaml --output "$paper_results/gate.json"
```

Camera-ready gate: seed the same way, then with
`GEODIVE_DATA_ROOT=~/grad/boundeo_dan GEODIVE_RESULTS_ROOT=$paper_results` run
`paper/tables.py --config paper/configs/tables.yaml --overwrite`, then
`paper/tables.py --config paper/configs/tables_camera_ready.yaml --overwrite`,
then `paper/verify.py --config paper/configs/verify_camera_ready.yaml`.

Full reference suite (about 15 minutes):

```bash
cd ~/grad/geodive_lean && GEODIVE_REFERENCE_ROOT=/Users/hamzaiqbal/grad/boundeo_dan GEODIVE_TEXT_REFERENCE_ROOT=/Users/hamzaiqbal/grad/boundeo_dan/results_pull/text_probe_dan uv run --locked --no-sync pytest -q -p no:randomly
```

Regenerate `main` after a `lean` change (push only when the user says so; the
`uv` that satisfies `required-version` is `~/.local/bin/uv`, not Homebrew's):

```bash
cd ~/grad/geodive_lean && sha=$(git rev-parse HEAD) && D=$(mktemp -d)/share && \
uv run --locked --no-sync python tools/make_shareable.py "$D" && \
cd ~/grad/geodive_submitted && git rm -rq . && rsync -a --exclude .git "$D/" ./ && \
git add -A && git commit -m "Shareable tree from lean $sha" && rm -rf "$(dirname "$D")"
```

Run a codex fix worker (background it with `nohup`; a foreground launch dies
with the tool timeout; `git log` in the worktree is the only authority on what
it did):

```bash
OPS=<scratchpad> nohup handoff/run_codex_worker.sh <worktree-path> <brief.md> <label> >/dev/null 2>&1 &
```

---

## 5. Rules that must not be broken

- **Cluster access only via `ssh -o BatchMode=yes tgi`.** Never `tgi1` or
  `tgi2`; each fires a two-factor push at the user. Never `scancel` a running
  job. At most three concurrent self-launched jobs.
- **Never `pip install` or `uv pip`** into any environment. `uv sync --locked`
  and `uv run --locked --no-sync` only.
- **`~/grad/boundeo_dan` is read-only.** It is reference data and the original
  implementation.
- **Nothing under `paper/submitted/` may change** except by an explicit,
  disclosed ruling. Both gate profiles must pass.
- **Never trust a worker's own summary about its side effects.** `git log` is
  the only authority. Verify diffs, suite counts, gates and snapshot hashes
  yourself before merging.
- **Disk is tight** (~11 GiB free). Never copy the repository. Delete scratch
  trees and their `.venv` when done.
- **Single runs are provisional.** Agent-reported numbers must be re-derived
  from artifacts before they are quoted anywhere.
- Commit and push only what the user asked for; an authorization to push in one
  session does not carry into the next.

## Release hosting checklist (ruling 210)

The upload needs the owner's credentials, so the shipped READMEs keep their no-URL statement until
these steps are done. Host both artifacts on the Hugging Face Hub under the `mvrl` organisation.

1. Create a **model** repository for the released adapter checkpoint and upload
   `cropmid_final.sanitized.ckpt` (1,212,697,188 bytes, sha256
   `767a96ad0f6ea817d0ba6e08f73812c143cb35d01a33dcef39aeaa9f053f45f6`).
2. Create a **dataset** repository for the artifact and reference bundle, preserving the historical
   directory names, which the frozen manifest pins and which therefore cannot be renamed.
3. Record the licence at upload: the code stays Apache-2.0; state the bundle's licence explicitly,
   since it is not automatically the code licence.
4. Capture the pinned revision hash of each repository, plus the byte size and SHA-256 of every file
   a reader is told to download.
5. Replace the "What you need that is not in this repository" entries in the root README with those
   pinned revisions, sizes and hashes, and delete the sentence stating that no download URL is
   claimed. Cite revisions, never a branch name.
6. Re-run both gate profiles and both shareable builds after the README edit, so the documentation
   contract tests see the final text.

## Pointer reproducibility (ruling 214)

The behaviour-cloned pointer's rerun residual is documented for readers in `run/README.md`. The
deterministic-CUDA protocol with a full retrain remains an optional follow-up, costing roughly
22 GPU-hours for the settling test plus the nine cells.

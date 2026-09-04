# GeoDIVE repo cleanup — handoff

Updated 2026-09-04 morning CDT. Everything below is verified state, not plan,
except where a paragraph says a worker is still running.

---

## 1. Where things are

| Thing | State |
|---|---|
| `github.com/mvrl/geodive` branch `lean` | `71e0d73` — full dev tree, all tests. **Local is 6 commits ahead, not pushed.** |
| `github.com/mvrl/geodive` branch `main` | `b7d6969` — stripped shareable tree, built from lean `21f2820` (**stale**) |
| `~/grad/geodive_lean` | worktree of the shared boundeo repo, on `geodive_lean` = `a526d28`, clean, remote `geodive` |
| `~/grad/geodive_submitted` | separate git repo, clone of `mvrl/geodive` `main`, clean |
| `~/grad/boundeo_dan` | **READ-ONLY** reference data + the original implementation. Never write here. |
| Cluster queue | nothing of ours running |

`lean` at `a526d28`, verified in this checkout: fast suite **548 passed / 42 skipped**;
full reference suite (both `GEODIVE_REFERENCE_ROOT=~/grad/boundeo_dan` and
`GEODIVE_TEXT_REFERENCE_ROOT=~/grad/boundeo_dan/results_pull/text_probe_dan`)
**588 passed / 1 skipped** at `e4b64ef`, plus one added seeded-gate test since;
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

**a. Review synthesis and fix briefs.** A thirteen-lens cold review (three
triage readers over `handoff/review_*.md`, ten fresh lenses), deduplicated and
adversarially verified, was running at the time of writing; its synthesis and
ready-to-run fix briefs go into the session scratchpad first and, if they land,
into `handoff/` and `lean`. If this file still says "running", the session that
wrote it did not get to finish; the findings files are the recoverable material.

**b. Owner decisions never ruled on** (ask, do not do): descent `preset` key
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

# GeoDIVE shareable tree — cold first-time read

Tree: `/Users/hamzaiqbal/grad/geodive_shareable_preview`. Read-only pass; env built once with
`uv sync --locked --all-extras`, everything else run as `uv run --locked --no-sync ... --dry-run`.
Lens: a reader who has the paper but not the code, starting at README.md and following only
the links and commands the docs give.

## What worked

Every documented command runs. All 7 eval dry-runs (eval/README.md:6-12), both train dry-runs
(train/README.md:6-7), all 4 paper dry-runs (paper/README.md:8-11), all 4 launch checks
(launch/README.md:5-10) exit 0. The flag contract at README.md:35 is exactly true: all 11 scripts
take `--config --output --overwrite --dry-run`; only `train/train.py` and `eval/cache.py` add
`--seed`; all but `train/export.py` and the 4 paper scripts add `--device`. The verify gate at
README.md:83 runs self-contained and prints one clean line:
`submitted profile verified: 56 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags, 115 modules`.
The synthetic smoke path is genuinely offline (no network, no data root). Those are real strengths
and the rest of this document should be read against them.

---

## Findings

### 1. Every documented run command uninstalls the extras the setup command installs — BLOCKER

README.md:14 sets the environment up with `uv run --locked --all-extras`. README.md:30 and every
subsequent documented command (eval/README.md:6-12, train/README.md:6-7, paper/README.md:8-11)
is `uv run --locked python ...` with no `--all-extras`. `uv run` syncs the project environment
first, and pyproject.toml declares no `default-extras`, so the second command tears down what the
first built. Measured with `uv sync --locked --dry-run`:

```
Would uninstall 26 packages
 - faiss-cpu==1.15.0 ... matplotlib==3.11.1 ... open-clip-torch==3.3.0 ... rasterio ... wandb
```

This bites directly: paper/README.md:39 says "`figures.py` needs the `figures` extra installed by
the root setup command", but the reader reaches `paper/figures.py` only after several commands
that have already removed matplotlib. Same for `encoders`/`text` (open-clip) and `systems` (faiss).

**Fix:** write `uv run --locked --all-extras` in every documented command, or add
`default-extras = ["train","encoders","text","zoomeye","figures","systems"]` under `[tool.uv]`
in pyproject.toml so plain `uv run` preserves them.

### 2. The published-numbers gate is also a style linter, and it is nearly out of headroom — BLOCKER

`geodive/reports/verification.py:322-339` (`_repository`) fails the gate when any file under
`geodive/` exceeds 600 lines or any function exceeds 60 lines. `repository` is a *required* check
(paper/configs/verify.yaml:14, verify_camera_ready.yaml:14), and a failure raises
`numbers gate: expected pass, got failures ['repository']` at verification.py:406 — the same
error shape as an actual numbers mismatch.

Current headroom, measured:

| Item | Value | Limit |
|---|---|---|
| `geodive/descent.py` | 582 lines | 600 |
| `geodive/reports/aggregates.py` | 556 lines | 600 |
| `geodive/bounds/fit.py:380` `fit_head` | 60 lines | 60 |

So a collaborator who adds 19 lines to `descent.py`, or *one* line to `fit_head`, makes
"verification against the published numbers" fail while every published number is still correct.
README.md:86-87 describes this as comparing "repository structure", which does not tell the reader
a line-length lint is inside their reproduction gate. This is the finding most likely to burn a
new collaborator on day one.

**Fix:** drop `repository` from `required_checks` and expose the lint as its own command
(`paper/verify.py --config .../lint.yaml`, or a ruff/flake8 config), or at minimum rename the check
`source_style` and document the two limits in README.md.

### 3. The external paper source bundle has no stated origin — BLOCKER

README.md:7 and paper/README.md:3 both say the bundle is required and "not included in this
repository" / "not distributed in this tree", and paper/README.md:3 says where to *unpack* it
(`$GEODIVE_DATA_ROOT`, under `results_pull/`, `results/`, `figures/`). No document says where to
*get* it: no URL, DOI, release asset, HF repo, or "email the authors". Everything except
`paper/verify.py` is therefore unreachable for a collaborator holding only this tree.

**Fix:** one sentence at paper/README.md:3 naming the bundle's location or the request procedure.

### 4. Verify only works when the results root is the checkout, contradicting Setup — CONFUSING

README.md:22 instructs `export GEODIVE_RESULTS_ROOT="$PWD/results"`. The verify command at
README.md:83 silently overrides that to `GEODIVE_RESULTS_ROOT="$PWD"`, and the same override
reappears at paper/README.md:32. A reader who followed Setup and runs verify without the inline
override gets an unhandled traceback, not a fail-fast message:

```
File ".../geodive/reports/aggregates.py", line 40, in load_json
ValueError: input: expected readable JSON, got .../results/paper/artifacts/manifest.json
```

The tracked snapshot lives at `paper/artifacts/` in the checkout, so the results root must be the
checkout — but nothing says so, and the two documented invocations differ from each other
(README.md:83 uses `$(mktemp -d)` for the data root, paper/README.md:32 uses `$paper_scratch/data`,
which does not exist) without explaining why either is chosen.

**Fix:** resolve the tracked snapshot relative to the repo rather than the results root; failing
that, add one line saying verify pins `GEODIVE_RESULTS_ROOT` to the checkout, and give the same
invocation in both files.

### 5. `verify_camera_ready.yaml` cannot run against the shipped tree and dies with a traceback — CONFUSING

Run exactly as README.md:83 but with `paper/configs/verify_camera_ready.yaml`:

```
ValueError: numbers gate: expected pass, got failures ['identities', 'camera_ready_flags']
```

preceded by a full Python traceback. paper/README.md:14-17 tells the reader to "Build and verify
the camera-ready profile with the tracked `tables_camera_ready.yaml` and `verify_camera_ready.yaml`
configs" — the word "tracked" invites the reader to think it is runnable like the submitted one.
It is not: it needs the bundle. paper/README.md:26 promises a `paper source bundle` error that
reports how many paths are missing; that message does not appear here.

**Fix:** say plainly that camera-ready verification requires the bundle, and route this failure
through the same `paper source bundle` error.

### 6. The one fully offline end-to-end demo is not documented as a chain — CONFUSING

The tree contains a complete CPU-only synthetic pipeline that needs no network and no data root:
`geodive/adapter/model.py:15` maps the smoke profile to a locally constructed
`TinyVisionBackbone` (`geodive/adapter/encoders.py:118`), and `geodive/cache/runner.py:55-56`
synthesizes the evalset in-process. Wiring, read from the configs:

```
train/config_smoke.yaml         -> results:train/image-smoke/released.ckpt
eval/configs/cache_smoke.yaml         (encoder: results:train/image-smoke/released.ckpt) -> caches/smoke
eval/configs/cache_patches_smoke.yaml (source_cache: results:caches/smoke)  -> caches/smoke.patches
eval/configs/fit_smoke.yaml / fit_all_smoke.yaml (cache: results:caches/smoke) -> heads/*
eval/configs/descent_smoke.yaml (cache: results:caches/smoke, preset: smoke.chain) -> descent/smoke.json
eval/configs/rerank_smoke.yaml  (records: results:descent/smoke.records.npz,
                                 patch_cache: results:caches/smoke.patches)  -> rerank/smoke.json
```

eval/README.md:29 names only four of these ("use `cache_smoke.yaml`, then
`cache_patches_smoke.yaml`, `fit_smoke.yaml`, and `fit_all_smoke.yaml`"), never mentions that
`cache_smoke.yaml` consumes a checkpoint produced by `train/config_smoke.yaml`, never mentions
`descent_smoke.yaml` or `rerank_smoke.yaml`, and then says "Full descent, rerank, and comparison
configs need real caches" — which a cold reader takes as "the smoke chain stops at fit". The
configs themselves disagree: both carry `preset: smoke.chain`, so the authors clearly think of it
as a chain. Answering the brief directly: I could *not* follow the smoke chain end to end from the
docs alone; I recovered it by reading the seven configs.

**Fix:** replace eval/README.md:29 with the six-command chain in order, starting at
`train/train.py --config train/config_smoke.yaml`, and label it as the offline demo.

### 7. No repository layout map; the root README names 3 of the 11 scripts — CONFUSING

Grepping the root README for entry points returns only `eval/cache.py`, `eval/descent.py`,
`paper/verify.py`. README.md:63 gives the pipeline as prose stage names — "data manifest, optional
adapter training, image cache, optional patch cache, bound fit, descent, reranking or comparisons,
paper tables, qualitative export, figures, and verification" — none of which are filenames. No file
in the tree contains a directory table. So the answer to "within five minutes, what are the eleven
scripts and which directory holds what" is: the one-line purpose is clear (README.md:3), but the
script inventory and the directory roles take four sub-READMEs plus `ls`, not five minutes.

For the record, the eleven are `train/train.py`, `train/export.py`, `eval/cache.py`, `eval/fit.py`,
`eval/descent.py`, `eval/rerank.py`, `eval/compare.py`, `paper/tables.py`, `paper/qualitative.py`,
`paper/figures.py`, `paper/verify.py`.

**Fix:** add two small tables to README.md — one mapping the seven top-level directories to their
role, one mapping each stage to its script and example config.

### 8. Nothing maps paper table/figure ids to the config that produces them — CONFUSING

The tree has 15 `compare_*.yaml` presets and artifacts named `s_t7_zoomeye.json`,
`m_t1_ablation.json`, `s_t10_synthetic_depth.json`. Nothing connects
`eval/configs/compare_zoomeye_llava.yaml` to S-T7, or `compare_synthetic_depth.yaml` to S-T10.
Table and figure ids appear in prose only at paper/README.md:26 and :39, plus the figure table in
paper/artifacts/reference_figures/README.md:5-15. For the stated audience — someone holding the
paper — "which command produced Table 3?" is the primary lookup, and it is unanswerable from the
docs.

**Fix:** add an id -> config -> artifact table to paper/README.md covering M-T1..M-T3, S-T1..S-T10,
M-F1..M-F5, S-F1..S-F4.

### 9. `paper/artifacts/` has seven undocumented sibling directories and 13 byte-identical duplicates — CONFUSING

Subdirectories: `tables/`, `reference_tables/`, `ledgers/`, `reference_ledgers/`,
`reference_figures/`, `submitted_values/`, `inputs/`. Measured with `cmp`: all 6 files in
`tables/` are byte-identical to their `reference_tables/` twins, and all 7 in `ledgers/` are
identical to `reference_ledgers/`. Grepping every `.md` for these directory names returns zero
hits outside `reference_figures/README.md`. The design is defensible — `geodive/reports/verification.py:248-251`
compares regenerated `tables/` against frozen `reference_tables/`, and in the shipped snapshot the
regenerated copy *is* the submitted one — but the reader is left staring at duplicated files with
no explanation.

**Fix:** a short `paper/artifacts/README.md` (or paragraph in paper/README.md) saying `tables/`
and `ledgers/` are regenerated outputs, `reference_*` are the frozen submitted copies they are
checked against, and `inputs/` are the aggregated stage results.

### 10. All 15 compare configs share one `run_id` — CONFUSING

`eval/configs/compare_*.yaml` line 1 is `run_id: compare-mechanisms` in every one of the fifteen,
including `compare_vas.yaml` (preset `vas.paper_fullgrid`), `compare_zoomeye_llava.yaml`
(preset `zoomeye.llava_caption_first_tiles4`), and `compare_tdm.yaml` (preset `tdm.paper`).
`run_id` is written into stage summaries (`geodive/descent_runner.py:40`,
`geodive/rerank_runner.py:80`), so provenance cannot distinguish fifteen different experiments;
only the `output` stem does.

**Fix:** set `run_id` per config from its preset, e.g. `run_id: compare-vas`.

### 11. `s74` is undefined shorthand in 12 config filenames — CONFUSING

`text_subset_s74.yaml`, `text_descent_gallery_s74.yaml`, `text_compare_rl_s74.yaml` and nine more.
The token appears in code (`geodive/compare_config.py:30,33`, `geodive/reports/text.py:17-19`) and
in filenames the reader must choose among at eval/README.md:31, but is expanded in no document.

**Fix:** expand it once in eval/README.md:31 (or rename the files to something self-describing).

### 12. `data_smoke.yaml` points at a fixture that does not ship — POLISH

`eval/configs/data_smoke.yaml:8` is `instance_metadata: data:smoke/instances.npz`. No such file
exists in the tree, `.gitignore:16` excludes `*.npz` anyway, and no README mentions this config.
The dry-run passes because dry-run does not touch the filesystem (README.md:33); a real run cannot.

**Fix:** ship the fixture, or delete the config.

### 13. pyproject declares a test surface that is not in the tree — POLISH (bloat)

pyproject.toml:57-62 defines three pytest markers and a `--slow` option:

```
"integration: exercises multiple pipeline contracts",
"reference: uses optional artifacts under GEODIVE_REFERENCE_ROOT",
"slow: long CPU replays, selected only with --slow",
```

The entire test suite is `tests/test_smoke.py`, 7 lines, asserting `geodive.__name__ == "geodive"`.
`GEODIVE_REFERENCE_ROOT` occurs nowhere else in the tree. `--slow` needs a `conftest.py` that does
not exist, so `pytest --slow` errors. No README mentions running tests at all.

**Fix:** delete the markers and the `dev` group, or ship the tests they describe; either way add
one line to README.md on how to run the suite.

### 14. Changelog voice in reader-facing docs — POLISH (bloat)

A first-time reader has no "before", so every "now" and "no longer" is a sentence they cannot use:

- paper/README.md:26 "The table stage **now** fails before aggregation..."
- paper/README.md:37 "...those checks are **no longer** labeled required."
- paper/README.md:14 "The submitted profile **remains** the default."
- eval/README.md:33 "Two TDM seed mappings **remain intentional**..."
- eval/README.md:27 "The data-manifest stage **intentionally** validates only..."

"remain intentional" in particular reads as a reply to a review comment the reader never saw.

**Fix:** state present behavior in the present tense; delete now / no longer / remains / intentionally.

### 15. paper/README.md:40 is written for a reviewer, not a user — POLISH (bloat)

The final paragraph ("Verification counts only artifacts, literals, records, or cells whose actual
and reference values were both visited. Zero comparisons fail rather than pass... An absent optional
selection on both sides is reported as `not_applicable`, not as a zero-comparison pass.") defends
the gate's methodology against an adversary. Someone running `paper/verify.py` needs to know it
exits non-zero on mismatch — which README.md:87 already says.

**Fix:** cut it, or move it to a docstring in `geodive/reports/verification.py`.

### 16. launch/README.md:21-41 is 20 lines of generic Slurm advice — POLISH (bloat)

Two exports, a paragraph explaining that a default CPU partition will queue or fail a GPU job, and
the reassurance "which costs nothing and consumes no allocation". The operative content is the two
`export` lines and the `sbatch --test-only` check.

**Fix:** compress to those two blocks plus one sentence.

### 17. The handoff directory carries a 1.0 GB `.venv/` and stale `__pycache__/` — POLISH

`du -sh .venv` = 1.0G; `geodive/__pycache__/*.pyc` present. Both are covered by .gitignore:2-4, so
a `git clone` is clean — this only bites if the tree is handed over as a directory copy or zip
(this preview has no `.git`, so it was copied).

**Fix:** hand over a clone or `git archive` output, not the working directory.

### 18. `geodive/` is 26 flat modules, 10 of them config loaders — POLISH (rename/move)

`cache_config.py compare_config.py descent_config.py figure_config.py fit_config.py
qualitative_config.py report_config.py rerank_config.py text_config.py train_config.py` sit at the
same level as the algorithms (`search.py`, `tree.py`, `descent.py`, `maxsim.py`, `metrics.py`).
The subpackages below (`adapter/ bounds/ cache/ comparisons/ data/ qualitative/ reports/`) are well
organized by contrast; the top level is where a reader loses the thread.

**Fix:** move the ten loaders into `geodive/config/` (keeping `config.py` as its base), leaving the
algorithms at top level.

### 19. The "data manifest" stage is run by `eval/cache.py` — POLISH (rename)

README.md:63 and eval/README.md:19 both call stage 1 "Data manifest", and eval/README.md:6 runs it
as `eval/cache.py --config eval/configs/data_validate.yaml`. A validation stage invoked through the
cache script costs every reader a double-take, and `geodive/cache_config.py:60-89` already
branches five ways on `mode` to serve it.

**Fix:** add a thin `eval/data.py` entry point, or rename the stage "cache validation" in both tables.

---

## Answers to the six questions

1. **Five-minute orientation:** partial. README.md:3 says what the repo does in one clear sentence.
   The eleven scripts and the directory roles are not available in five minutes — findings 7 and 8.
2. **The verify command:** yes, found at README.md:79-87 and it runs clean and self-contained on
   the first try. Where the *artifact bundle* comes from is clear (tracked at `paper/artifacts/`);
   where the *paper source bundle* comes from is not stated anywhere — finding 3. Two footguns
   around it: findings 2 and 4.
3. **Smoke chain end to end:** not from the docs alone. Recovered from the configs — finding 6.
4. **Docs vs tree contradictions:** findings 1 (setup vs run commands), 2 ("repository structure"
   vs a line-length lint), 4 (results root), 5 (camera-ready described as runnable), 6 ("need real
   caches" vs shipped smoke configs), 12 (missing fixture), 13 (declared markers, absent tests).
5. **Bloat:** findings 13, 14, 15, 16, 17, plus the 13 byte-identical duplicates in finding 9.
6. **Rename / move:** findings 18 (`geodive/config/`), 19 (`eval/data.py`), 9 (name the
   `paper/artifacts/` subdirectories), 10 (per-preset `run_id`), 11 (expand or rename `s74`).

## Verdict

Not tonight. Findings 1, 2 and 3 are each enough to stall a collaborator on their first evening,
and all three are small edits: add `--all-extras` to the documented commands, take the style lint
out of the required numbers gate, and say where the paper bundle comes from. Findings 6 and 7 —
document the offline smoke chain, add a layout and script table — are the difference between a tree
that reads as finished and one that reads as a handoff. With those five done, the rest is polish and
this is a good tree to share: every command works, the verify gate is a genuinely strong front door,
and the package internals are cleanly organized.

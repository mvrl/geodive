# GeoDIVE shareable tree — cold structural review

Tree read: `/Users/hamzaiqbal/grad/geodive_shareable_preview` (2026-09-03 preview).
Read-only. Environment built with `uv sync --locked --all-extras` (clean, exit 0);
static analysis via an AST import graph. No GPU, no data, no edits.

Scale: 19,094 Python LOC, 92 modules, 62 eval configs, 7 paper configs, 8 READMEs.
`geodive/` is 18,849 of those lines; `geodive/reports/` alone is 4,072 (22%), and the
actual retrieval method (`descent.py`, `search.py`, `rerank.py`, `maxsim.py`) is 1,732 (9%).

Severity key: **structural** = a newcomer takes a wrong turn or a file is in the wrong
place; **confusing** = correct but reads wrong; **polish** = cosmetic.

---

## A. Top-level split

The brief assumed `geodive/ train/ eval/ paper/ launch/ tools/ envs/`. The tree actually
has **no `tools/`**, and has an unlisted **`tests/`**. Everything below is against what is there.

### A1. `tests/` holds a single 7-line import assertion — **structural**
`tests/test_smoke.py:1-7` is the entire test suite, yet `pyproject.toml:52-57` registers
three pytest markers (`integration`, `reference`, `slow`) and a `--slow` flag that nothing
uses. A reader who sees `tests/` plus three markers assumes a real suite exists and goes
looking for it.
*Fix:* either drop `tests/` and the three markers, or say in the top README that the shipped
check is the dry-run ladder in the per-directory READMEs, not pytest.

### A2. `eval/` contains training and data-validation, not just evaluation — **confusing**
`eval/fit.py:1` fits bound heads (a supervised training loop, `geodive/bounds/fit.py:442` lines),
and `eval/cache.py` also runs `mode: validate`, a data-manifest step (`eval/configs/data_validate.yaml:3`).
Meanwhile the actual model training lives in `train/`. So "training" is split across two
top-level directories on a distinction the names do not convey.
*Fix:* rename `eval/` → `run/` (it is "run one pipeline stage"), or move `fit.py` to `train/fit.py`.

### A3. `envs/` mixes an env-var template with a second Python project — **structural**
`envs/geodive.env.example` is five shell lines; `envs/zoomeye/pyproject.toml` is a complete
second package manifest for a Linux CUDA vLLM stack that a site administrator must build.
These are unrelated kinds of thing under one name.
*Fix:* move the template to the root as `.env.example` and rename `envs/zoomeye/` → `zoomeye_runtime/`.

### A4. `paper/artifacts/` is simultaneously a tracked input and a generated output path — **structural**
`paper/configs/tables.yaml:2` sets `output: paper/artifacts`, which resolves under
`$GEODIVE_RESULTS_ROOT` (`paper/README.md:20`). The root README's verify recipe
(`README.md:84`) sets `GEODIVE_RESULTS_ROOT="$PWD"`. Follow that export and then run
`paper/tables.py` and you overwrite the tracked submitted snapshot in place. The same
path string means two different directories depending on one env var.
*Fix:* rename the tracked copy to `paper/submitted/` and leave `paper/artifacts` as an
output-only name; no code change beyond the config paths.

### A5. `launch/` is the clearest directory in the tree — **no action**
`launch/README.md:20-33` names the missing-partition failure explicitly and gives
`sbatch --test-only` as the free check. This is the model the other READMEs should follow.

---

## B. Inside `geodive/`

### B1. Eleven `*_config.py` modules sit beside the packages they configure — **structural**
`geodive/` has 34 top-level entries; 11 are config modules (`cache_config.py`,
`compare_config.py`, `descent_config.py`, `figure_config.py`, `fit_config.py`,
`qualitative_config.py`, `report_config.py`, `rerank_config.py`, `text_config.py`,
`train_config.py`, plus `config.py`). Five of the eleven do not share a name with the
package they configure, so a reader cannot find the schema from the code:

| config module | actually configures |
|---|---|
| `geodive/fit_config.py` | `geodive/bounds/` |
| `geodive/train_config.py` | `geodive/adapter/` |
| `geodive/compare_config.py` | `geodive/comparisons/` |
| `geodive/report_config.py`, `figure_config.py`, `qualitative_config.py`, `text_config.py` | `geodive/reports/` (four configs, one package) |
| `geodive/cache_config.py` | `geodive/cache/` **and** `geodive/data/` (`DataConfig`, line 28) |

*Fix:* move each into its package as `config.py` (`geodive/bounds/config.py`,
`geodive/adapter/config.py`, …), keeping `geodive/config.py` as the shared loader.

### B2. `descent` and `rerank` are the only stages not packaged — **structural**
Every other stage is a package with an internal `runner.py` (`geodive/cache/runner.py`,
`geodive/bounds/runner.py`, `geodive/comparisons/runner.py`, `geodive/data/runner.py`,
`geodive/adapter/runner.py`, `geodive/reports/runner.py`). Descent and rerank instead
scatter three flat siblings each at package top level: `geodive/descent.py`,
`descent_config.py`, `descent_runner.py`; `geodive/rerank.py`, `rerank_config.py`,
`rerank_runner.py` — plus `geodive/search.py` and `geodive/maxsim.py`, which are their
algorithm cores and are named as if they were general utilities.
*Fix:* `geodive/descent/{__init__,core,config,runner}.py` and
`geodive/rerank/{__init__,core,config,runner,maxsim}.py`; `search.py` moves into `descent/`.

### B3. `geodive/reports/verify.py` (17 lines) vs `geodive/reports/verification.py` (411) — **confusing**
Two modules, same package, near-identical names. `verify.py:9-18` is a type check plus a
profile-equality check that then calls `verification.run_verification`. It is a three-hop
chain: `paper/verify.py` (21 lines) → `reports/verify.py` (17) → `reports/verification.py`.
*Fix:* fold `verify.py`'s two checks into `verification.py` and delete the module.

### B4. Five distinct things are named "qualitative" — **confusing**
`geodive/qualitative/` (package), `geodive/qualitative_config.py`,
`geodive/reports/qualitative.py` (a *different* 31-line module),
`geodive/reports/renderers/qualitative_traversal.py`, `paper/qualitative.py`,
`paper/configs/qualitative.yaml`. `geodive/reports/qualitative.py` and
`geodive/qualitative/` are unrelated packages that an import line cannot distinguish.
*Fix:* delete `geodive/reports/qualitative.py` (it is a 20-line path-resolver around
`geodive/qualitative/export_cases.py:export_case_pack`) and let `paper/qualitative.py`
call `export_case_pack` directly.

### B5. `geodive/comparisons/common.py` is a genuine grab-bag — **confusing**
`geodive/comparisons/common.py:1` holds two dataclasses (`ArmSpec:18`, `ComparisonOutput:29`),
two row-builder helpers (`empty_rows:36`, `append_visit:45`), a record freezer
(`canonical_records:64`), a metric aggregator (`summary_table:71`) and a summary factory
(`comparison_output:89`) — four unrelated concerns behind the least informative name available.
*Fix:* rename to `geodive/comparisons/spec.py` and move `empty_rows`/`append_visit`/
`canonical_records` next to the schema they build in `geodive/records.py`.

### B6. One-caller abstractions that only restate their input — **polish**
- `geodive/descent_runner.py:17-33` `_runner_options` hand-copies 17 `DescentConfig`
  fields into a `RunnerOptions` dataclass declared in `geodive/descent.py`. Two schemas,
  one caller, no divergence.
- `geodive/adapter/export.py:1-17` wraps `checkpoint.export_checkpoint` and prints the path.
- `geodive/reports/numbers_gate/gate.py:83` is one function re-exported through
  `numbers_gate/__init__.py:6`, itself only imported by `verification.py`.
*Fix:* have `run_descent` take `DescentConfig`; delete `adapter/export.py` and point
`train/export.py` at `checkpoint.export_checkpoint`.

### B7. Cross-package import of a private name — **confusing**
`geodive/data/runner.py:8` does `from geodive.data.instances import _read_metadata`. A
leading underscore that four modules away is part of the contract is not private.
*Fix:* rename to `read_metadata` and add it to `geodive/data/instances.py`'s exports.

### B8. `geodive/reports/figures.py:20` and `geodive/reports/qualitative.py:11` compute
`REPOSITORY_ROOT = Path(__file__).resolve().parents[2]` — **confusing**
This works only because `pyproject.toml:41-42` installs the project editable. A wheel
install silently resolves to `site-packages`.
*Fix:* resolve repo-relative inputs from an explicit config key or `GEODIVE_REPO`, not `__file__`.

---

## C. Naming

### C1. "arm" means four different things — **structural**
This is the single worst naming problem in the tree.
1. A **comparison preset** in a registry: `ArmSpec` (`geodive/comparisons/common.py:18`),
   `ARM_SPECS` (`comparisons/__init__.py:17`), `get_arm_spec:23`. The docstring on line 1
   even says "Register comparison **presets** behind a flat **ArmSpec** surface", and the
   error at line 28 reads `preset: expected one of {...}` while raising from `ARM_SPECS`.
2. A **traversal scoring policy** in descent: `descent_router.yaml:7-19` lists
   `arms: [cosine, tdm, variance_fixedk, zoomaware, direct_pinball, sizeaware, oracle, …]`,
   validated at `geodive/descent_config.py:67-70`.
3. An **integer column** in the record schema: `geodive/records.py:14`, decoded via
   `records.arms[...]` at `records.py:164-165`.
4. A **redundant config key**: `CompareConfig.arm_spec` (`geodive/compare_config.py:81`).

*Fix:* `ArmSpec`→`ComparisonSpec`/`ARM_SPECS`→`COMPARISON_SPECS`; descent `arms`→`policies`;
keep `arm` only as the record-schema column and say so in a one-line comment at `records.py:14`.

### C2. `arm_spec` is a required config key that must equal `preset.split(".")[0]` — **structural**
`geodive/compare_config.py:155-157` rejects any `arm_spec` other than `_ARM_NAMES[preset]`.
All 15 shipped configs comply exactly (`compare_otm.yaml:3-4` `preset: otm.image_fullgrid`
/ `arm_spec: otm`). The key carries no information and can only be wrong.
*Fix:* delete the field from `CompareConfig` and the 15 YAMLs; derive it in the loader.

### C3. `preset` means two different things — **confusing**
In `compare`, `preset` selects code (`comparisons/runner.py:37 get_arm_spec(config.preset)`).
In `descent`, `preset` is a free-form label that is *string-split* for provenance:
`geodive/descent_runner.py:42` `"dataset": config.preset.split(".", 1)[0]`.
*Fix:* rename the descent key to `label` and record `dataset` explicitly (see C4).

### C4. Descent summaries record `dataset: "image"` — **confusing**
Following C3: `descent_router.yaml:4` sets `preset: image.router_all_arms`, so every descent
summary JSON claims `"dataset": "image"`. The dataset is Dense20K; "image" is the modality
lane. `text_descent_gallery_s74.yaml:4` likewise yields `"dataset": "text"`.
*Fix:* add an explicit `dataset:` key to `DescentConfig`; call the existing one `lane`.

### C5. All 15 comparison configs share `run_id: compare-mechanisms` — **confusing**
`grep '^run_id:' eval/configs/compare_*.yaml` → 15/15 identical, including
`compare_otm.yaml:1`, `compare_zoomeye_llava.yaml:1`, `compare_tdm.yaml:1`. `run_id` is
written into every output summary (`comparisons/runner.py:42`), so a ZoomEye result file
says it came from a mechanisms run.
*Fix:* set each to its own stem (`compare-otm`, `compare-zoomeye-llava`, …).

### C6. "zoomeye" names two unrelated systems — **confusing**
`geodive/descent.py:30` `ZOOMEYE_BIASES = {f"zoomeye_b{v:02d}": v/10.0 …}` is a depth-bias
*heuristic* used as a descent policy; `geodive/comparisons/zoomeye/` (6 modules, 960 lines,
its own vLLM runtime under `envs/zoomeye/`) is the MLLM *baseline system*. A reader seeing
`zoomeye_b04` in `descent_router.yaml:12` will assume it invokes the MLLM.
*Fix:* rename the descent policies `depthbias_b00…b10` and note the provenance in a comment.

### C7. Head class names are internal codenames — **confusing**
`geodive/bounds/heads.py:20` `M1cModule` ("Predict a positive query-conditional residual over
node cosine") and `heads.py:120` `RungModule` ("Preserve the variance-head bundle schema").
`M1c` and `Rung` appear nowhere else in the tree or in any README. `RungModule`'s docstring
says its purpose is preserving a schema — i.e. it exists for back-compat.
Registry name/seed-label mismatch too: `bounds/registry.py:124` registers `variance_fixedk`
with `seed_label="variance_shared"`.
*Fix:* `M1cModule`→`ResidualBound`, `RungModule`→`VarianceBound`; make the seed label match.

### C8. `get_head_spec` special-cases a name it refuses — **polish**
`geodive/bounds/registry.py:147-149` raises on the literal `"bound"` to disambiguate
`cv_adaptive.bound` (registered at line 138 with the comment "The text-adaptive protocol
requires this distinct arm and seed identity"). A registry that documents an alias by
rejecting it is a leftover from a rename.
*Fix:* drop the special case; the generic `KeyError` path already lists the valid names.

### C9. `s74` is used in 14 filenames and never defined — **polish**
`eval/configs/text_*_s74.yaml` (14 files), `paper/configs/tables.yaml:5`
`ablation_text_s74.json`. Only `text_subset_s74.yaml:5 n_sites: 74` reveals the meaning,
and no README says it.
*Fix:* one sentence in `eval/README.md:31` ("`s74` = the 74-site text subset").

### C10. Module docstrings follow one imperative-verb template throughout — **polish**
92 module docstrings, all opening `Define…` (15), `Run…` (14), `Provide…` (14), `Expose…` (11),
`Build…` (11). Several carry no information: `geodive/script.py:1` "Provide the small shared
contract used by executable scripts"; `geodive/__init__.py:1` "Expose GeoDIVE's stable shared
contract types"; `geodive/costs.py:1` "Represent traversal caps and stable budget labels".
The uniform cadence plus the recurring abstraction nouns ("contract", "surface", "identity",
"custody") reads as machine-generated. The *error* idiom (`f"x: expected Y, got Z"`) is
consistent and genuinely good — keep it.
*Fix:* rewrite the ~20 contentless one-liners to say what the module does; leave the rest.

### C11. Internal working-directory names leak into a public config — **polish**
`paper/configs/tables.yaml` references 57 external paths named for internal history:
`results_pull/text_probe_dan/` (line 5, a collaborator's first name),
`results_pull/embargo_control/` (19), `results_pull/closure_check/` (17),
`results_pull/tdm_adopt_v2/r2/beam/ambient111.json` (26),
`figures/dev/D10_synthetic_depth/` (52), `results_pull/unified_2026-08-28/` (×12).
*Fix:* rename the bundle's directories to asset-facing names before release, or move this
config out of the public tree with the bundle (see D2).

---

## D. Bloat

### D1. ~530 lines of caption code are unreachable by construction — **structural**
`geodive/cache_config.py:64-68` **refuses** the four modes `captions`, `caption_merge`,
`context`, `caption_example`. `load_cache_config` is the only loader for those configs, so
none of the following can ever run:
- `geodive/data/captions.py` (281 lines), `geodive/data/caption_prompt.py` (42),
  `geodive/data/text_context.py` (131)
- four dispatch branches, `geodive/cache/runner.py:74-88`, and the six-way union type at `74:70-71`
- four config dataclasses plus eight nested option dataclasses,
  `geodive/text_config.py:44,60,69,82` and their validators at `211-228`
- the `lmdeploy`, `rasterio` and `pyproj` entries in the `text` extra (`pyproject.toml:24-27`),
  which nothing else imports

Both READMEs already disclaim this surface (`README.md:9` "Multimodal caption generation is
outside the supported command surface"; `eval/README.md:31` "not shipped as executable recipes").
*Fix:* delete all of the above; the disclaimer sentences then become unnecessary too.

### D2. `paper/` is 4,072 library lines that no external reader can run — **structural**
`geodive/reports/` (22% of the library) plus `paper/` exists to rebuild and self-verify the
submitted numbers. It requires the external source bundle, which `README.md:7` says is
"not distributed in this tree". Of the four `paper/*.py` entry points, only `verify.py` runs
without it — and what it verifies is the tree against its own tracked copy (see D3).
*Fix:* keep it (reproducibility is the point) but demote it in the README ordering so the
method is what a newcomer meets first, and move `geodive/reports/` → `geodive/paper/` so the
name matches the top-level directory it serves.

### D3. `paper/artifacts/tables/` and `reference_tables/` are byte-identical — **structural**
`diff -rq` returns clean for both `tables/` vs `reference_tables/` (6 `.tex` files) and
`ledgers/` vs `reference_ledgers/` (7 `.json`). Thirteen duplicated tracked files, and the
gate configured at `paper/configs/verify.yaml:9-15` compares each pair — i.e. compares the
snapshot to itself.
*Fix:* delete `reference_tables/` and `reference_ledgers/`, point the gate at `tables/` and
`ledgers/`, and drop the `tables`/`identities` checks that become tautological.

### D4. `faiss-cpu` is declared and never imported — **polish**
`pyproject.toml:29` `systems = ["faiss-cpu>=1.7"]`. `grep -rn faiss` over the tree returns
nothing: `geodive/comparisons/systems.py:28` reads ANN timings from a JSON file instead.
*Fix:* delete the `systems` extra.

### D5. `pdftoppm` (Poppler) is an undeclared hard requirement — **structural**
`geodive/figure_compare.py:20` shells out to `pdftoppm`, and `geodive/reports/figures.py:123`
runs `compare_pdfs` on **every** asset, so `paper/figures.py` cannot complete without Poppler.
It is absent from `pyproject.toml`, from `README.md`, and from `paper/README.md:37`, which
mentions only "the `figures` extra".
*Fix:* add "requires Poppler (`pdftoppm`) on PATH" to `paper/README.md`.

### D6. ZoomEye "parameters" are fake knobs — **confusing**
`geodive/compare_config.py:112-117` rejects any `budget_pcts` other than `(5.0, 10.0, 25.0)`,
any `tiles` other than `4`, any `k_values` other than `(1, 5, 10)`. They are presented as
configuration and admit exactly one value each.
*Fix:* move the three constants into `comparisons/zoomeye/run.py` and drop them from the schema
and from `compare_zoomeye_llava.yaml:6-9,66,71`.

### D7. `compare_zoomeye_*.yaml` spell out `query_indices: 0…49` as 50 list items — **polish**
`eval/configs/compare_zoomeye_llava.yaml:19-69`; both files are 75 lines, the two largest configs
in the tree, for one integer of information.
*Fix:* accept `query_limit: 50` (the schema already lists a `query_limit` key at `compare_config.py:128`).

### D8. `.gitignore` names eight files that are not in the tree — **polish**
`.gitignore:23-30` lists specific `paper/assets/static/` PNGs and a `.pptx`, but
`paper/assets/static/README.md:1-3` says those sources were moved to an archive tag.
*Fix:* replace the eight lines with `paper/assets/static/*` plus a `!README.md` negation.

### D9. Three unused pytest markers — **polish**
`pyproject.toml:53-56` (`integration`, `reference`, `slow`) with no test using them. See A1.

---

## E. The README set

Eight READMEs: root (93 lines), `eval/` (33), `train/` (21), `paper/` (41), `launch/` (45),
`envs/zoomeye/` (7), `paper/assets/static/` (3), `paper/artifacts/reference_figures/` (15).

**They do not repeat each other** — this is the strongest part of the tree. Each
per-directory README is a Needs/Writes/Cost table plus its own dry-run ladder, and only the
root carries setup, data layout and the stage ordering. Cross-links run one way (root →
children, `README.md:73`). Keep the structure.

Two problems:

### E1. The root README has no table of contents and buries the method — **confusing**
93 lines of prose with nine `##` sections and no index. A newcomer meets "Setup" and a
13-row data-layout table before learning what descent *is* or where the code lives. Nothing
in any README names `geodive/descent.py`, `geodive/search.py` or `geodive/bounds/` — the
reader is never told where the contribution is implemented.
*Fix:* add this ToC and a "Where the method lives" section after Scope:

```
1. Scope
2. Where the method lives   <- NEW: descent.py / search.py / bounds/ / rerank.py, ~1,700 lines
3. Setup
4. Quick check
5. Data layout
6. Workflow  (the stage table)
7. Per-directory guides  (train / eval / paper / launch)
8. Verify
9. Cite
```

### E2. `README.md:5` opens by promising code the reader cannot run — **polish**
The Scope paragraph leads with the paper-artifact snapshot and the undistributed source
bundle before the reader knows what the repo does.
*Fix:* move the bundle caveat below the workflow table; open Scope with the method.

---

## Proposed tree (renames and moves only)

```
README.md  LICENSE  pyproject.toml  uv.lock  .env.example      # A3
geodive/
  __init__.py  config.py  io.py  rng.py  script.py             # shared loader + plumbing
  protocol.py  records.py  metrics.py  costs.py  tree.py       # shared contracts
  descent/     __init__.py core.py search.py config.py runner.py       # B2
  rerank/      __init__.py core.py maxsim.py config.py runner.py       # B2
  bounds/      __init__.py heads.py registry.py fit.py targets.py
               bundle.py calibration.py config.py runner.py            # B1 (was fit_config)
  cache/       __init__.py image.py patches.py text.py subset.py
               schema.py config.py runner.py                           # B1
  data/        __init__.py instances.py evalset.py crops.py
               config.py runner.py                                     # B1; captions.* deleted (D1)
  adapter/     … config.py runner.py                                   # B1 (was train_config)
  comparisons/ __init__.py spec.py …  config.py runner.py               # B1, B5
  qualitative/ __init__.py mine.py export_cases.py config.py           # B1, B4
  paper/       (was reports/) aggregates.py tables.py publish.py
               provenance.py verification.py figures.py figure_compare.py
               config.py runner.py  numbers_gate/  renderers/  table_templates/   # B3, D2
run/           (was eval/)  cache.py fit.py descent.py rerank.py compare.py  configs/   # A2
train/         train.py export.py  *.yaml
paper/         tables.py figures.py qualitative.py verify.py  configs/
               submitted/   (was artifacts/, reference_* deleted)      # A4, D3
               assets/
launch/        (unchanged — A5)
zoomeye_runtime/  (was envs/zoomeye/)                                  # A3
```

**Cost.** The moves are mechanical: 11 config modules relocated (B1), two packages created
(B2), three directories renamed (A2, A3, A4). Every import of a moved module is a
`from geodive.X import` line and the import graph is shallow — `geodive.io` has 33 importers,
everything else ≤22 — so a single sed pass plus `uv run python -c "import geodive"` covers it.
The three verify-gate configs (`paper/configs/verify*.yaml:6 source_root: geodive`) and the
`repository` check in `verification.py` hash the source tree, so **the gate must be
re-baselined after any move** — that, not the edits, is the real cost. The deletions (D1, D3,
D4, D9) are independent of the moves and safe on their own.

---

## Counts

| Severity | Findings |
|---|---|
| structural | A1, A3, A4, B1, B2, C1, C2, D1, D2, D3, D5 — 11 |
| confusing | A2, B3, B4, B5, B7, B8, C3, C4, C5, C6, C7, D6, E1 — 13 |
| polish | B6, C8, C9, C10, C11, D4, D7, D8, D9, E2 — 10 |

**Verdict.** The conventions are strong and consistent — one 21-line CLI shim per stage
(`geodive/script.py:29`), one typed loader per stage, one atomic-write path (`geodive/io.py`),
one error idiom, per-directory Needs/Writes/Cost tables. What is weak is *where things sit*
and *what they are called*. Nothing here is a correctness defect that blocks release.

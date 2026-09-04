# Finding A4 follow-up report

## Outcome

The tracked 70-file snapshot moved from paper/artifacts to paper/submitted in one 100% path-only rename. No file below the snapshot changed bytes. The generated table paths remain results-root-relative at paper/artifacts, and that checkout-relative output directory is ignored.

The empty untracked envs directory was removed. HANDOFF.md and handoff/ were not edited. No commit was pushed.

## What moved

The move covers all 70 tracked files:

- PROVENANCE.json and manifest.json.
- Seventeen input JSON files.
- Seven submitted ledgers.
- Nine submitted reference PDFs and their README.
- Seven submitted reference ledgers and seven camera-ready reference ledgers.
- Six submitted reference tables and six camera-ready reference tables.
- static_manifest.json.
- One submitted-value JSON file.
- Six generated submitted tables.

Every rename is recorded by Git at 100% similarity.

## Files edited and why

- .gitignore: ignores paper/artifacts when the checkout itself is a results root.
- CLAUDE.md: seeds camera-ready output from paper/submitted while keeping the real data bundle as GEODIVE_DATA_ROOT.
- README.md: links the tracked manifest at paper/submitted, distinguishes tracked input from results output, documents the default results-root behavior, and gives the corrected two-root verification recipe.
- paper/README.md: documents paper/submitted as the tracked snapshot, preserves paper/artifacts as the generated output layout, and updates submitted and camera-ready recipes.
- paper/assets/static/README.md: points tracked static metadata and submitted PDFs to paper/submitted.
- paper/configs/qualitative.yaml: changes the repository-relative case manifest from paper/artifacts to paper/submitted.
- tests/fixtures/resolved_configs.json: updates only inputs.cases for paper/configs/qualitative.yaml from paper/artifacts/inputs/m_f4_qualitative.json to paper/submitted/inputs/m_f4_qualitative.json. All results-root-resolved values stay unchanged.
- tests/smoke/test_cli.py: adds test_submitted_gate_uses_a_seeded_results_root with separate empty data and seeded results roots.
- tests/unit/test_figures.py: reads frozen figure inputs and references from paper/submitted.
- tests/unit/test_manifest.py: reads the tracked manifest from paper/submitted and explicitly maps its unchanged results:paper/artifacts producer paths into the tracked snapshot for identity checks.
- tests/unit/test_reports.py: reads frozen report inputs and ledgers from paper/submitted.
- tests/unit/test_shareable.py: reads the tracked manifests from paper/submitted, maps output paths to tracked snapshot paths for strip checks, removes PYTHONPATH use, seeds a separate results root, and runs the submitted gate.
- tests/unit/test_tables.py: reads frozen table inputs from paper/submitted.
- tests/unit/test_verification.py: reads frozen camera-ready table and ledger references from paper/submitted.

No file in tools required an edit: tools/shareable_strip.txt does not name the snapshot, and tools/make_shareable.py copies tracked files without treating the old path specially.

## Root-resolution findings

geodive.io defaults GEODIVE_RESULTS_ROOT to GEODIVE_DATA_ROOT/results when GEODIVE_RESULTS_ROOT is unset. paper/verify.py and the publication loaders do not default it to the checkout. The README now states the consequence: a fresh clone has no paper/artifacts until a build or seed creates it.

The qualitative cases key was different from the prefixed results paths. Its loader leaves the unprefixed value relative, and geodive/publication/qualitative.py joins it to the repository root. The config and its one resolved-fixture value therefore move to paper/submitted. A dry run emitted this value verbatim:

~~~text
"cases": "paper/submitted/inputs/m_f4_qualitative.json",
~~~

## Grep residue

Command:

~~~text
grep -rIn "paper/artifacts" . --exclude-dir=.git --exclude-dir=.venv | grep -v "results:paper/artifacts" | grep -v "^./paper/submitted/"
~~~

Output:

~~~text
./paper/README.md:3:The tracked `paper/submitted/` directory is the submitted snapshot. Publication builds write the same layout below `$GEODIVE_RESULTS_ROOT/paper/artifacts/`. Rebuilding it requires the external GeoDIVE artifact/reference bundle described in the root README. Unpack the bundle at `$GEODIVE_DATA_ROOT`; `paper/configs/tables.yaml` names the exact `results_pull/`, `results/`, and `figures/` paths, including nine `results_pull/rl_pointer_v4/cell_s*_f*.records.npz` files.
./paper/README.md:26:| Tables | Every profile-required `bundle_inputs` path, relative to `$GEODIVE_DATA_ROOT`, plus the hand-frozen `paper/artifacts/inputs/s_f4_money_traversal.json` and `paper/artifacts/inputs/m_f4_qualitative.json` in the results root | `$GEODIVE_RESULTS_ROOT/paper/artifacts` | Seconds to minutes |
./paper/README.md:45:Keep normal table and figure builds under the usual results directory. Running `paper/tables.py` with `GEODIVE_RESULTS_ROOT="$PWD"` writes the ignored `paper/artifacts/` output directory in this checkout; it does not write the tracked snapshot.
./paper/README.md:55:cp -R paper/submitted "$paper_results/paper/artifacts"
./paper/README.md:70:cp -R paper/submitted "$paper_results/paper/artifacts"
./paper/configs/tables.yaml:2:output: paper/artifacts
./paper/configs/tables_camera_ready.yaml:2:output: paper/artifacts
./handoff/review_first_time.md:90:ValueError: input: expected readable JSON, got .../results/paper/artifacts/manifest.json
./handoff/review_first_time.md:93:The tracked snapshot lives at `paper/artifacts/` in the checkout, so the results root must be the
./handoff/review_first_time.md:171:paper/artifacts/reference_figures/README.md:5-15. For the stated audience — someone holding the
./handoff/review_first_time.md:178:### 9. `paper/artifacts/` has seven undocumented sibling directories and 13 byte-identical duplicates — CONFUSING
./handoff/review_first_time.md:189:**Fix:** a short `paper/artifacts/README.md` (or paragraph in paper/README.md) saying `tables/`
./handoff/review_first_time.md:304:   the first try. Where the *artifact bundle* comes from is clear (tracked at `paper/artifacts/`);
./handoff/review_first_time.md:313:   `paper/artifacts/` subdirectories), 10 (per-preset `run_id`), 11 (expand or rename `s74`).
./handoff/rerank_timeout_diagnosis.md:84:Grepped `/Users/hamzaiqbal/grad/geodive_lean/paper/artifacts/` for
./handoff/review_structure.md:42:### A4. `paper/artifacts/` is simultaneously a tracked input and a generated output path — **structural**
./handoff/review_structure.md:43:`paper/configs/tables.yaml:2` sets `output: paper/artifacts`, which resolves under
./handoff/review_structure.md:48:*Fix:* rename the tracked copy to `paper/submitted/` and leave `paper/artifacts` as an
./handoff/review_structure.md:255:### D3. `paper/artifacts/tables/` and `reference_tables/` are byte-identical — **structural**
./handoff/review_structure.md:300:`envs/zoomeye/` (7), `paper/assets/static/` (3), `paper/artifacts/reference_figures/` (15).
./handoff/NEXT_TASK_reorg.md:40:  paper/artifacts/       -> paper/submitted/       (finding A4: the tracked
./handoff/NEXT_TASK_reorg.md:45:For paper/artifacts -> paper/submitted you must update every reference: the
./handoff/NEXT_TASK_reorg.md:92:   under paper/artifacts/ before: prove it with a sha256 comparison of the two
./handoff/DECISIONS.md:794:     They now state `device: cuda` explicitly. Nothing under paper/artifacts
./handoff/DECISIONS.md:799:     `paper/artifacts/reference_tables_camera_ready/`, point
./tests/smoke/test_cli.py:98:    shutil.copytree(ROOT / "paper/submitted", results_root / "paper/artifacts")
./tests/unit/test_shareable.py:57:    shutil.copytree(target / "paper/submitted", target / "results/paper/artifacts")
./tests/unit/test_shareable.py:121:                prefix = "paper/artifacts/"
./tests/fixtures/resolved_configs.json:1947:  "input_manifest": "fixture-data/results/paper/artifacts/manifest.json",
./tests/fixtures/resolved_configs.json:1953:   "money_manifest": "fixture-data/results/paper/artifacts/inputs/s_f4_money_traversal.json",
./tests/fixtures/resolved_configs.json:1961:   "reference_root": "fixture-data/results/paper/artifacts/reference_figures",
./tests/fixtures/resolved_configs.json:1973:  "static_manifest": "fixture-data/results/paper/artifacts/static_manifest.json",
./tests/fixtures/resolved_configs.json:2076:  "output": "fixture-data/results/paper/artifacts",
./tests/fixtures/resolved_configs.json:2168:  "output": "fixture-data/results/paper/artifacts",
./README.md:172:M-F4 also consumes the cases produced by `paper/configs/qualitative.yaml`. Paths in the output column are below `$GEODIVE_RESULTS_ROOT/paper/artifacts/`.
./README.md:176:The verifier reads generated artifacts from `$GEODIVE_RESULTS_ROOT/paper/artifacts/`. A fresh clone has no `paper/artifacts/` until a build writes it or a seed creates it. When `GEODIVE_RESULTS_ROOT` is unset, it defaults to `$GEODIVE_DATA_ROOT/results`, not the checkout.
./README.md:184:cp -R paper/submitted "$paper_results/paper/artifacts"
./.gitignore:23:paper/artifacts/
./HANDOFF.md:22:`git status --porcelain paper/artifacts` empty.
./HANDOFF.md:87:`paper/artifacts/` → `paper/submitted/`, `ArmSpec` → `ComparisonSpec`, and the
./HANDOFF.md:193:- **Nothing under `paper/artifacts/` (soon `paper/submitted/`) may change**
./CLAUDE.md:37:cp -R paper/submitted "$paper_results/paper/artifacts"
~~~

The HANDOFF.md and handoff/ lines are protected historical material and remain because the task forbids editing those paths. Every other residue is a generated-output description, seed destination, output-path mapping, or resolved results-root fixture. The two output keys remain unchanged.

## Validation

### 1. Snapshot byte identity

The mandated checksum command wrote 70 rows to after_submitted.sha. The supplied before.sha uses ./ path labels, while the mandated command produces paper/artifacts/ path labels. Because sort -k2 also sees those different prefixes, the literal diff cannot be empty.

Verbatim outputs:

~~~text
before files: 70
after files: 70
Files /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/fixreorg/before.sha and /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/fixreorg/after_submitted.sha differ
diff -q exit: 1
path-normalized resorted diff exit: 0
hash-multiset diff exit: 0
~~~

Normalizing only ./ to paper/artifacts/ and re-sorting produces an empty diff. Independently sorting and comparing the 70 SHA-256 values also produces an empty diff. No artifact hash differs.

### 2. Seeded submitted gate

~~~text
submitted profile verified: 62 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags
~~~

### 3. Camera-ready gate

The submitted snapshot seeded the scratch results root. The submitted table build, camera-ready table build, and camera-ready gate ran against the real read-only bundle.

~~~text
camera_ready profile verified: 154 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags
~~~

### 4. Fast suite without reference roots

~~~text
.sss.................................................................... [ 12%]
.................................................................sss.s.. [ 24%]
.s.......................................sss............................ [ 36%]
....................................................s................ss. [ 48%]
...ssss.ssss..........................................ss................ [ 61%]
......ss......................................................s......... [ 73%]
..............sssssssss......................s.......................... [ 85%]
......................ss.................ss............................. [ 97%]
.............s                                                           [100%]
=============================== warnings summary ===============================
tests/smoke/test_stage_chain.py::test_cpu_stage_chain_builds_reloadable_artifacts
  /Users/hamzaiqbal/grad/geodive_lean_fixreorg/.venv/lib/python3.11/site-packages/lightning/pytorch/trainer/setup.py:175: GPU available but not used. You can set it by doing `Trainer(accelerator='gpu')`.

tests/smoke/test_stage_chain.py::test_cpu_stage_chain_builds_reloadable_artifacts
  /Users/hamzaiqbal/grad/geodive_lean_fixreorg/.venv/lib/python3.11/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'train_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=7` in the `DataLoader` to improve performance.

tests/smoke/test_stage_chain.py::test_cpu_stage_chain_builds_reloadable_artifacts
  /Users/hamzaiqbal/grad/geodive_lean_fixreorg/.venv/lib/python3.11/site-packages/lightning/pytorch/trainer/connectors/data_connector.py:434: The 'val_dataloader' does not have many workers which may be a bottleneck. Consider increasing the value of the `num_workers` argument` to `num_workers=7` in the `DataLoader` to improve performance.

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
548 passed, 42 skipped, 3 warnings in 32.88s
~~~

The baseline differs by one passing test. The added test is tests/smoke/test_cli.py::test_submitted_gate_uses_a_seeded_results_root; it exercises the required two-root seeded-gate recipe.

### 5. Shareable profiles, locked sync, and submitted gate

Both profiles built into scratch directories. The submitted tree ran UV_OFFLINE=1 uv sync --locked --quiet, then its seeded gate passed. The quiet sync emitted no output. All scratch build directories, including their .venv, were deleted.

~~~text
/private/tmp/geodive-fixa4-share-submitted.Dn4i8P
/private/tmp/geodive-fixa4-share-camera.lVosBu
submitted profile verified: 62 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags
~~~

### 6. Import

PATH=/Users/hamzaiqbal/.local/bin:$PATH uv run --locked --no-sync python -c "import geodive" exited 0 and emitted no output.

### 7. Commit and clean worktree

git status --porcelain emitted no output. The commit count from e4b64ef is:

~~~text
1
~~~

No later validation dirtied the worktree.

## Git log

~~~text
a526d28 Move the tracked snapshot to paper/submitted
~~~

## Git diff stat

~~~text
 .gitignore                                         |   2 ++
 CLAUDE.md                                          |  11 ++++++--
 README.md                                          |  21 ++++++++------
 paper/README.md                                    |  31 +++++++++++++++------
 paper/assets/static/README.md                      |   2 +-
 paper/configs/qualitative.yaml                     |   2 +-
 paper/{artifacts => submitted}/PROVENANCE.json     |   0
 .../inputs/m_f3_pareto.json                        |   0
 .../inputs/m_f4_qualitative.json                   |   0
 .../inputs/m_t1_ablation.json                      |   0
 .../inputs/m_t2_rerank.json                        |   0
 .../inputs/m_t3_size_strata.json                   |   0
 .../inputs/prose_controls.json                     |   0
 .../inputs/s_f4_money_traversal.json               |   0
 .../inputs/s_t10_synthetic_depth.json              |   0
 .../inputs/s_t1_text_grid.json                     |   0
 .../inputs/s_t2_text_encoders.json                 |   0
 .../inputs/s_t3_image_encoders.json                |   0
 .../inputs/s_t4_strata.json                        |   0
 .../inputs/s_t5_main_full.json                     |   0
 .../{artifacts => submitted}/inputs/s_t6_blom.json |   0
 .../inputs/s_t7_zoomeye.json                       |   0
 .../inputs/s_t8_policies.json                      |   0
 .../inputs/s_t9_mechanisms.json                    |   0
 paper/{artifacts => submitted}/ledgers/m_t3.json   |   0
 paper/{artifacts => submitted}/ledgers/s_t1.json   |   0
 paper/{artifacts => submitted}/ledgers/s_t10.json  |   0
 paper/{artifacts => submitted}/ledgers/s_t6.json   |   0
 paper/{artifacts => submitted}/ledgers/s_t7.json   |   0
 paper/{artifacts => submitted}/ledgers/s_t8.json   |   0
 paper/{artifacts => submitted}/ledgers/s_t9.json   |   0
 paper/{artifacts => submitted}/manifest.json       |   0
 .../reference_figures/README.md                    |   0
 .../reference_figures/m_f1.pdf                     | Bin
 .../reference_figures/m_f2.pdf                     | Bin
 .../reference_figures/m_f3.pdf                     | Bin
 .../reference_figures/m_f4.pdf                     | Bin
 .../reference_figures/m_f5.pdf                     | Bin
 .../reference_figures/s_f1.pdf                     | Bin
 .../reference_figures/s_f2.pdf                     | Bin
 .../reference_figures/s_f3.pdf                     | Bin
 .../reference_figures/s_f4.pdf                     | Bin
 .../reference_ledgers/m_t3.json                    |   0
 .../reference_ledgers/s_t1.json                    |   0
 .../reference_ledgers/s_t10.json                   |   0
 .../reference_ledgers/s_t6.json                    |   0
 .../reference_ledgers/s_t7.json                    |   0
 .../reference_ledgers/s_t8.json                    |   0
 .../reference_ledgers/s_t9.json                    |   0
 .../reference_ledgers_camera_ready/m_t3.json       |   0
 .../reference_ledgers_camera_ready/s_t1.json       |   0
 .../reference_ledgers_camera_ready/s_t10.json      |   0
 .../reference_ledgers_camera_ready/s_t6.json       |   0
 .../reference_ledgers_camera_ready/s_t7.json       |   0
 .../reference_ledgers_camera_ready/s_t8.json       |   0
 .../reference_ledgers_camera_ready/s_t9.json       |   0
 .../reference_tables/supp_tab_encoders.tex         |   0
 .../reference_tables/supp_tab_main_full.tex        |   0
 .../reference_tables/supp_tab_strata.tex           |   0
 .../reference_tables/supp_tab_text_encoders.tex    |   0
 .../reference_tables/tab_ablation_joint.tex        |   0
 .../reference_tables/tab_rerank.tex                |   0
 .../supp_tab_encoders.tex                          |   0
 .../supp_tab_main_full.tex                         |   0
 .../supp_tab_strata.tex                            |   0
 .../supp_tab_text_encoders.tex                     |   0
 .../tab_ablation_joint.tex                         |   0
 .../reference_tables_camera_ready/tab_rerank.tex   |   0
 .../{artifacts => submitted}/static_manifest.json  |   0
 .../submitted_values/tab_ablation_joint.json       |   0
 .../tables/supp_tab_encoders.tex                   |   0
 .../tables/supp_tab_main_full.tex                  |   0
 .../tables/supp_tab_strata.tex                     |   0
 .../tables/supp_tab_text_encoders.tex              |   0
 .../tables/tab_ablation_joint.tex                  |   0
 .../{artifacts => submitted}/tables/tab_rerank.tex |   0
 tests/fixtures/resolved_configs.json               |   2 +-
 tests/smoke/test_cli.py                            |  20 +++++++++++++
 tests/unit/test_figures.py                         |  10 +++----
 tests/unit/test_manifest.py                        |  29 +++++++++++--------
 tests/unit/test_reports.py                         |   6 ++--
 tests/unit/test_shareable.py                       |  20 ++++++++++---
 tests/unit/test_tables.py                          |   2 +-
 tests/unit/test_verification.py                    |   4 +--
 84 files changed, 114 insertions(+), 48 deletions(-)
~~~

## Could not do exactly as written

The direct checksum diff cannot be empty because the supplied before.sha stores paths as ./..., while the required after_submitted.sha command stores the same paths as paper/artifacts/.... I did not alter the supplied baseline or the mandated output to conceal that mismatch. The path-normalized, re-sorted comparison and the independent hash-multiset comparison both exit 0 across all 70 files.

Everything else completed. The repository has exactly one new commit on e4b64ef, the worktree is clean, all scratch builds were deleted, and nothing was pushed.


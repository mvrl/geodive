# GeoDIVE layout reorganization report

Base commit: `ed28c4a17d801580c9532e819967b487ced1a9a0`

Branch: `geodive_lean_fixreorg`

The package/configuration reorganization, directory renames other than A4, two small folds, and the two vocabulary renames are committed in four commits. The tracked publication snapshot remains at `paper/artifacts` because the specified A4 seeded-root design changes verification behavior; the exact blocker and retained layout are documented below.

## 1. Test baselines and final suites

### Baseline ordinary suite

Command:

```sh
uv run --locked --no-sync pytest -q -p no:randomly
```

Verbatim counts line:

```text
547 passed, 42 skipped, 3 warnings in 50.63s
```

### Final ordinary suite

Command:

```sh
uv run --locked --no-sync pytest -q -p no:randomly
```

Verbatim counts line:

```text
547 passed, 42 skipped, 3 warnings in 80.96s (0:01:20)
```

There are zero failures, and the passed count did not drop. No test file moved. One test function followed the policy vocabulary rename: `test_base_seed_mode_rejects_non_tdm_arms` became `test_base_seed_mode_rejects_non_tdm_policies` in `tests/unit/test_descent.py`.

### Final full reference-backed suite

Command:

```sh
GEODIVE_REFERENCE_ROOT=/Users/hamzaiqbal/grad/boundeo_dan \
GEODIVE_TEXT_REFERENCE_ROOT=/Users/hamzaiqbal/grad/boundeo_dan/results_pull/text_probe_dan \
  uv run --locked --no-sync pytest -q -p no:randomly
```

Verbatim counts line:

```text
588 passed, 1 skipped, 3 warnings in 1577.58s (0:26:17)
```

There are zero failures. The one skip is the remaining environment-dependent test; all 41 reference-backed tests skipped by the ordinary suite ran.

The module/function size gate also passed directly:

```sh
uv run --locked --no-sync pytest -q -p no:randomly tests/unit/test_module_size.py
```

```text
2 passed in 0.64s
```

Final relevant module sizes:

```text
     597 geodive/descent/core.py
     485 geodive/records.py
    1082 total
```

## 2. Publication gates

### Baseline submitted gate

Command:

```sh
paper_scratch="$(mktemp -d)"
GEODIVE_DATA_ROOT="$paper_scratch" GEODIVE_RESULTS_ROOT="$PWD" \
  uv run --locked --no-sync python paper/verify.py --config paper/configs/verify.yaml \
  --output "$paper_scratch/gate.json"
rm -rf "$paper_scratch"
```

Verbatim summary line:

```text
submitted profile verified: 62 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags
```

### Final submitted gate

The same command produced the identical line:

```text
submitted profile verified: 62 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags
```

### Baseline camera-ready gate

Command:

```sh
camera_root=$(mktemp -d /private/tmp/geodive_fixreorg_camera.XXXXXX)
mkdir -p "$camera_root/paper"
cp -R paper/artifacts "$camera_root/paper/artifacts"
export GEODIVE_DATA_ROOT=/Users/hamzaiqbal/grad/boundeo_dan GEODIVE_RESULTS_ROOT="$camera_root"
uv run --locked --no-sync python paper/tables.py --config paper/configs/tables.yaml --overwrite
uv run --locked --no-sync python paper/tables.py --config paper/configs/tables_camera_ready.yaml --overwrite
uv run --locked --no-sync python paper/verify.py --config paper/configs/verify_camera_ready.yaml
rm -rf -- "$camera_root"; unset GEODIVE_DATA_ROOT GEODIVE_RESULTS_ROOT
```

The table commands were silent. Verbatim gate line:

```text
camera_ready profile verified: 154 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags
```

### Final camera-ready gate

The same command produced the identical line:

```text
camera_ready profile verified: 154 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags
```

The summary lines match baseline modulo nothing.

### Source-tree digest handling

`geodive/publication/verification.py::_gate_identities` computes and records `source_tree_sha256`, the lock digest, resolved report/verify config digests, and input counts in the new gate output. No verifier path compares `source_tree_sha256` with a frozen expected digest. The moved source therefore changes recorded provenance but does not require or permit a frozen-gate rebaseline.

Computed with the gate's exact relative-path-plus-byte algorithm:

```text
baseline source_tree_sha256: d0897a075897ca3fea209da05329c5909bf757b00cf28026cbebf6d4765a05f5
final source_tree_sha256: 245a1f2e84be7b683cd889c8b8afb2d8ce129cdcfaef406fa23c0d1b165a6903
```

Re-baselined frozen identities: none. Frozen tables, ledgers, figures, artifact identities, and expected cells were not changed. Both gates still compare and pass all of them.

## 3. Snapshot byte identity

Baseline command:

```sh
find paper/artifacts -type f -exec shasum -a 256 {} + | sort -k2 > /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/fixreorg/artifacts_before.sha
wc -l /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/fixreorg/artifacts_before.sha
```

```text
70
```

Final command, using the retained snapshot path because A4 was blocked:

```sh
find paper/artifacts -type f -exec shasum -a 256 {} + | sort -k2 > /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/fixreorg/artifacts_final.sha
sed 's#paper/artifacts/#paper/SNAPSHOT/#' artifacts_before.sha > artifacts_before.normalized.sha
sed 's#paper/artifacts/#paper/SNAPSHOT/#' artifacts_final.sha > artifacts_final.normalized.sha
wc -l artifacts_final.sha
diff -u artifacts_before.normalized.sha artifacts_final.normalized.sha
```

Verbatim count:

```text
70
```

Verbatim `diff` output is empty:

```text
```

No file under the tracked snapshot changed.

## 4. Shipped-config dry runs and resolved fixture

The inventory is every `*.yaml` under the then-current execution-config directory, `train/`, and `paper/configs/`: 50 run configs, 5 train configs, and 7 paper configs.

Baseline result:

```text
shipped configs: 62; dry-run passed: 62; failed: 0
```

Final result, with each config dispatched through its owning script using `uv run --locked --no-sync` and scratch-only roots:

```text
shipped configs: 62; dry-run passed: 62; failed: 0
```

Fixture regeneration command and verbatim output:

```sh
uv run --locked --no-sync python tools/freeze_resolved_configs.py
```

```text
resolved configs: 62 written to /Users/hamzaiqbal/grad/geodive_lean_fixreorg/tests/fixtures/resolved_configs.json
```

The resolved-config semantic diff contains exactly 24 key replacements across 12 descent recipes. Each recipe replaces `arms` with `policies` and `baseline_arm` with `baseline_policy`; all list items, their order, and every baseline string are identical:

| Recipe |
|---|
| `run/configs/descent_adaptive.yaml` |
| `run/configs/descent_adaptive_maxsim.yaml` |
| `run/configs/descent_budget_sweep.yaml` |
| `run/configs/descent_controls.yaml` |
| `run/configs/descent_mechanisms.yaml` |
| `run/configs/descent_router.yaml` |
| `run/configs/descent_smoke.yaml` |
| `run/configs/descent_tdm_paper.yaml` |
| `run/configs/text_descent_ablation_s74.yaml` |
| `run/configs/text_descent_adaptive_s74.yaml` |
| `run/configs/text_descent_gallery_s74.yaml` |
| `run/configs/text_descent_tower_s74.yaml` |

Structural comparison output counts a removed and added key separately:

```text
structural changes: 48
```

Those 48 entries are the 24 old-key removals and 24 new-key additions. There are no unequal leaf values.

## 5. CPU smoke chain

The six commands in `run/README.md` ran without `--dry-run`, in order, with fresh scratch data, checkpoint, and results roots. The wrapper used `set -e`, so each printed PASS line proves that command exited zero before the next command started.

```sh
uv run --locked --no-sync python train/train.py --config train/config_smoke.yaml --device cpu
uv run --locked --no-sync python run/cache.py --config run/configs/cache_smoke.yaml --device cpu
uv run --locked --no-sync python run/cache.py --config run/configs/cache_patches_smoke.yaml --device cpu
uv run --locked --no-sync python run/fit.py --config run/configs/fit_smoke.yaml --device cpu
uv run --locked --no-sync python run/descent.py --config run/configs/descent_smoke.yaml --device cpu
uv run --locked --no-sync python run/rerank.py --config run/configs/rerank_smoke.yaml --device cpu
```

Verbatim completion lines:

```text
`Trainer.fit` stopped: `max_epochs=1` reached.
PASS train/train.py train/config_smoke.yaml
PASS run/cache.py run/configs/cache_smoke.yaml
PASS run/cache.py run/configs/cache_patches_smoke.yaml
PASS run/fit.py run/configs/fit_smoke.yaml
PASS run/descent.py run/configs/descent_smoke.yaml
PASS run/rerank.py run/configs/rerank_smoke.yaml
```

The scratch smoke tree was deleted after the checks.

## 6. Shareable profiles

Commands and verbatim output:

```sh
uv run --locked --no-sync python tools/make_shareable.py /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/fixreorg/shareable_submitted
uv run --locked --no-sync python tools/make_shareable.py /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/fixreorg/shareable_camera_ready --profile camera_ready
```

```text
/private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/fixreorg/shareable_submitted
/private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/fixreorg/shareable_camera_ready
```

`tools/shareable_strip.txt` names no moved path, so it required no textual edit. Its path-resolution test passed in the ordinary and reference-backed suites, and both builds above resolved the full strip list.

In the submitted tree, the scratch-directory shell initially resolved `/opt/homebrew/bin/uv` 0.9.6, which correctly rejected the repository's `required-version = ">=0.11"`:

```sh
uv sync --locked
```

```text
error: Required uv version `>=0.11` does not match the running version `0.9.6`
```

The installed current uv was then selected explicitly without changing the project:

```sh
PATH=/Users/hamzaiqbal/.local/bin:$PATH uv sync --locked
PATH=/Users/hamzaiqbal/.local/bin:$PATH uv run --locked --no-sync python -c "import geodive"
```

Verbatim sync summary lines; the import was silent and exited zero:

```text
Using CPython 3.11.11
Creating virtual environment at: .venv
Resolved 82 packages in 15ms
Built geodive @ file:///private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/fixreorg/shareable_submitted
Installed 63 packages in 1.15s
```

The submitted shareable passes its retained-layout standalone gate:

```text
submitted profile verified: 62 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags
```

The requested seeded gate could not pass for the A4 reason below. Reproducing the behavior by copying the unchanged snapshot to a scratch results root gives:

```text
ValueError: numbers gate: expected pass, got failures ['identities']
seeded gate exit: 1
```

Cleanup command outcome:

```text
shareable trees deleted
```

Both profile trees are absent after cleanup, including the submitted tree's `.venv`.

## 7. Mechanical changes

### Path moves

Git detects 105 rename pairs. The table covers every moved path; recursive rows preserve each suffix one-for-one.

| Old path | New path | Coverage |
|---|---|---:|
| `envs/geodive.env.example` | `.env.example` | 1 file |
| `geodive/cache_config.py` | `geodive/cache/config.py` | 1 file |
| `geodive/fit_config.py` | `geodive/bounds/config.py` | 1 file |
| `geodive/train_config.py` | `geodive/adapter/config.py` | 1 file |
| `geodive/compare_config.py` | `geodive/comparisons/config.py` | 1 file |
| `geodive/qualitative_config.py` | `geodive/qualitative/config.py` | 1 file |
| `geodive/report_config.py` | `geodive/publication/config.py` | 1 file |
| `geodive/figure_config.py` | `geodive/publication/figure_config.py` | 1 file |
| `geodive/figure_compare.py` | `geodive/publication/figure_compare.py` | 1 file |
| `geodive/descent.py` | `geodive/descent/core.py` | 1 file |
| `geodive/search.py` | `geodive/descent/search.py` | 1 file |
| `geodive/descent_config.py` | `geodive/descent/config.py` | 1 file |
| `geodive/descent_runner.py` | `geodive/descent/runner.py` | 1 file |
| `geodive/rerank.py` | `geodive/rerank/core.py` | 1 file |
| `geodive/maxsim.py` | `geodive/rerank/maxsim.py` | 1 file |
| `geodive/rerank_config.py` | `geodive/rerank/config.py` | 1 file |
| `geodive/rerank_runner.py` | `geodive/rerank/runner.py` | 1 file |
| `geodive/comparisons/common.py` | `geodive/comparisons/spec.py` | 1 file |
| `geodive/reports/**` | `geodive/publication/**` | every retained file, preserving its relative suffix |
| `eval/**` | `run/**` | README, five scripts, and all 50 configs, preserving each relative suffix |
| `envs/zoomeye/README.md` | `zoomeye_runtime/README.md` | 1 file |
| `envs/zoomeye/pyproject.toml` | `zoomeye_runtime/pyproject.toml` | 1 file |

`geodive/descent/__init__.py` and `geodive/rerank/__init__.py` are new package entry points, not moves. They re-export exactly the old flat modules' `__all__` surfaces. The old flat modules are absent; there are no compatibility shims or `sys.path` changes. `uv run --locked --no-sync python -c "import geodive"` is silent and exits zero.

`geodive/text_config.py` stays at the package root because its types and loaders are consumed by adapter training, cache/subset construction, and publication aggregation; no single package owns it. `geodive/config.py` remains the shared root loader.

`figure_config.py` keeps that filename inside `publication` because it preserves the existing concept name and sits beside `figure_compare.py` and the figure implementation.

`envs/` genuinely mixed two concerns: one repository environment template and an independent ZoomEye Python/CUDA runtime. The template moved to `.env.example`; the two-file runtime moved cleanly to `zoomeye_runtime/`.

B3 folds the two checks from `geodive/reports/verify.py` into `geodive/publication/verification.py`; `verify.py` is deleted, and its exact error messages remain unchanged. B5 moves `empty_rows`, `append_visit`, and `canonical_records` next to their schema in `geodive/records.py`. That module is 485 lines. The local `plain_rank` import in `append_visit` avoids a cycle.

The historical producer paths in the byte-frozen snapshot manifest remain `eval/...`. Live producer generation uses `run/...`; `tests/unit/test_manifest.py` maps the immutable historical prefix to the current script location when validating those frozen records.

### Identifier renames

| Old identifier/key | New identifier/key |
|---|---|
| `ArmSpec` | `ComparisonSpec` |
| `ARM_SPECS` | `COMPARISON_SPECS` |
| `get_arm_spec` | `get_comparison_spec` |
| `DescentConfig.arms` | `DescentConfig.policies` |
| `RunnerOptions.arms` | `RunnerOptions.policies` |
| `DescentConfig.baseline_arm` | `DescentConfig.baseline_policy` |
| `RunnerOptions.baseline_arm` | `RunnerOptions.baseline_policy` |
| descent YAML key `arms` | descent YAML key `policies` |
| descent YAML key `baseline_arm` | descent YAML key `baseline_policy` |
| `VARIANCE_ARMS` | `VARIANCE_POLICIES` |
| `FIT_FREE_ARMS` | `FIT_FREE_POLICIES` |
| `_known_arm` | `_known_policy` |
| `_fit_arm_names` | `_fit_policy_names` |
| descent-policy locals named `arm` | locals named `policy` |

The applied rule is: `arm` remains wherever it is a persisted record/head field, an index into a record arm catalog, or a decoded record label. It becomes `policy` when it is a descent configuration choice; comparison registry/API terms become `comparison` or `preset`.

Borderline decisions:

- `CanonicalRecords.arms`, the `arm` column, the NPZ `arms` catalog, `HeadRecord.arm`, and all readers/writers remain unchanged. `geodive/records.py` marks `arm` as the stable record column.
- Rerank `arms` and `adapter_overlap.parameters.arms` select names from record columns, so they remain unchanged.
- Descent result JSON fields `config.arms` and adaptive selection `arm` remain serialized result-schema fields; their Python source values are `config.policies`/`policy`.
- Comparison result JSON field `arm_spec` remains a serialized output-contract field. It is not a configuration key, and renaming it would change generated artifact bytes. The `CompareConfig` schema and every shipped config contain no `arm_spec` input key, confirming C2 was already complete.
- Persisted preset IDs and output stems such as `image.router_all_arms`, `image.mechanism_arms`, and `router_all_arms.json` remain unchanged identities.
- Comparison implementations that construct or inspect canonical record catalogs keep `arm` locals. Comparison registry metadata uses `ComparisonSpec` throughout.

### Cache import consequence

Moving `cache_config.py` under `geodive.cache` means importing the config first executes the package initializer. The initializer uses lazy public re-exports so lightweight configuration and script imports do not eagerly import Lightning/Matplotlib. The same public cache names remain available.

## 8. A4 limitation

The required `paper/artifacts -> paper/submitted` design was attempted and then fully reverted as instructed because it cannot work without changing stage behavior.

The proposed standalone recipe places both `GEODIVE_DATA_ROOT` and `GEODIVE_RESULTS_ROOT` at the seeded scratch root. Seeding `paper/artifacts` necessarily creates a top-level `paper/` path under that same data root. `_external_root_mounted` treats any nonempty data root as an externally mounted reference bundle. The identities check then requires every snapshot-declared available external input, which a standalone snapshot seed does not contain. The exact failure is:

```text
ValueError: numbers gate: expected pass, got failures ['identities']
```

Making that seed pass would require changing external-root detection or the identities gate, which is stage/gate behavior and is forbidden by the mechanical-change constraint. Therefore:

- `paper/artifacts` remains the tracked, byte-identical snapshot.
- `paper/submitted` was not created.
- `paper/artifacts/` was not ignored.
- repository-relative snapshot documentation and tests retain the working layout.
- the existing checkout-results-root standalone gate and the camera-ready scratch-copy gate both pass unchanged.
- the requested submitted-shareable seeded gate is the one validation that could not pass.

The focused attempted seeded tests failed consistently at the same identity check:

```text
tests/unit/test_shareable.py::test_stripped_tree_imports_and_every_script_dry_runs
tests/smoke/test_cli.py::test_submitted_gate_uses_a_seeded_results_root
ValueError: numbers gate: expected pass, got failures ['identities']
```

No alternative design was invented.

## 9. Commits and diff

Command:

```sh
git log --oneline ed28c4a17d801580c9532e819967b487ced1a9a0..HEAD
```

Verbatim output:

```text
e4b64ef Rename comparison specs and descent policies
fbe7282 Reorganize execution and publication paths
ccfa31b Package descent and rerank stages
b2cdc1f Move configuration modules into their packages
```

Command:

```sh
git diff --stat ed28c4a17d801580c9532e819967b487ced1a9a0..HEAD
```

Verbatim output:

```text
 envs/geodive.env.example => .env.example           |   0
 .gitignore                                         |   3 +-
 CLAUDE.md                                          |   6 +-
 README.md                                          |  39 +--
 geodive/{train_config.py => adapter/config.py}     |   0
 geodive/adapter/export.py                          |   2 +-
 geodive/adapter/runner.py                          |   2 +-
 geodive/adapter/train.py                           |   2 +-
 geodive/{fit_config.py => bounds/config.py}        |   0
 geodive/bounds/runner.py                           |   2 +-
 geodive/cache/__init__.py                          |  25 +-
 geodive/{cache_config.py => cache/config.py}       |   2 +-
 geodive/cache/runner.py                            |   2 +-
 geodive/comparisons/__init__.py                    |  18 +-
 geodive/comparisons/adapter_overlap.py             |  12 +-
 geodive/comparisons/baselines.py                   |   9 +-
 geodive/comparisons/cascade.py                     |   7 +-
 .../{compare_config.py => comparisons/config.py}   |   0
 geodive/comparisons/mechanisms.py                  |  11 +-
 geodive/comparisons/otm.py                         |   9 +-
 geodive/comparisons/rl_pointer/evaluate.py         |   7 +-
 geodive/comparisons/runner.py                      |   8 +-
 geodive/comparisons/sampled_targets.py             |   5 +-
 geodive/comparisons/{common.py => spec.py}         |  43 +---
 geodive/comparisons/synthetic_depth.py             |   9 +-
 geodive/comparisons/systems.py                     |   4 +-
 geodive/comparisons/tdm.py                         |  10 +-
 geodive/comparisons/vas.py                         |  11 +-
 geodive/comparisons/zoomeye/__init__.py            |   2 +-
 geodive/comparisons/zoomeye/run.py                 |  11 +-
 geodive/comparisons/zoomeye/search.py              |   2 +-
 geodive/data/instances.py                          |   2 +-
 geodive/data/runner.py                             |   2 +-
 geodive/descent/__init__.py                        |  23 ++
 geodive/{descent_config.py => descent/config.py}   |  24 +-
 geodive/{descent.py => descent/core.py}            | 123 +++++----
 geodive/{descent_runner.py => descent/runner.py}   |   9 +-
 geodive/{ => descent}/search.py                    |   0
 geodive/{reports => publication}/__init__.py       |   0
 geodive/{reports => publication}/aggregates.py     |   8 +-
 geodive/{reports => publication}/assets.py         |   0
 .../{report_config.py => publication/config.py}    |   0
 geodive/{ => publication}/figure_compare.py        |   0
 geodive/{ => publication}/figure_config.py         |   2 +-
 geodive/{reports => publication}/figures.py        |  10 +-
 .../numbers_gate/__init__.py                       |   4 +-
 .../{reports => publication}/numbers_gate/cells.py |   0
 .../numbers_gate/profiles.py                       |   2 +-
 .../numbers_gate/rerank.py                         |   2 +-
 geodive/{reports => publication}/provenance.py     |   8 +-
 geodive/{reports => publication}/publish.py        |  16 +-
 geodive/{reports => publication}/qualitative.py    |   2 +-
 .../{reports => publication}/renderers/__init__.py |   0
 .../renderers/corpus_map.py                        |   2 +-
 .../renderers/money_traversal.py                   |   2 +-
 .../renderers/order_stats.py                       |   2 +-
 .../renderers/pareto_pair.py                       |   2 +-
 .../renderers/qualitative_traversal.py             |   2 +-
 .../renderers/rerank_frontier.py                   |   2 +-
 .../{reports => publication}/renderers/style.py    |   0
 geodive/{reports => publication}/runner.py         |  14 +-
 .../table_templates/supp_tab_encoders.tex          |   0
 .../table_templates/supp_tab_main_full.tex         |   0
 .../table_templates/supp_tab_strata.tex            |   0
 .../table_templates/supp_tab_text_encoders.tex     |   0
 .../table_templates/tab_ablation_joint.tex         |   0
 .../table_templates/tab_rerank.tex                 |   0
 geodive/{reports => publication}/tables.py         |   6 +-
 geodive/{reports => publication}/text.py           |   0
 geodive/{reports => publication}/verification.py   |  27 +-
 .../config.py}                                     |   0
 geodive/records.py                                 |  39 +++
 geodive/reports/verify.py                          |  15 --
 geodive/rerank/__init__.py                         |  29 +++
 geodive/{rerank_config.py => rerank/config.py}     |   0
 geodive/{rerank.py => rerank/core.py}              |   4 +-
 geodive/{ => rerank}/maxsim.py                     |   0
 geodive/{rerank_runner.py => rerank/runner.py}     |   8 +-
 launch/README.md                                   |   4 +-
 launch/zoomeye.sbatch                              |  16 +-
 paper/figures.py                                   |   4 +-
 paper/qualitative.py                               |   4 +-
 paper/tables.py                                    |   4 +-
 paper/verify.py                                    |   4 +-
 {eval => run}/README.md                            |  28 +-
 {eval => run}/cache.py                             |   4 +-
 {eval => run}/compare.py                           |   4 +-
 {eval => run}/configs/cache_image.yaml             |   0
 {eval => run}/configs/cache_patches.yaml           |   0
 {eval => run}/configs/cache_patches_smoke.yaml     |   0
 {eval => run}/configs/cache_smoke.yaml             |   0
 {eval => run}/configs/compare_adapter_overlap.yaml |   0
 {eval => run}/configs/compare_baselines.yaml       |   0
 {eval => run}/configs/compare_cascade.yaml         |   0
 .../configs/compare_mechanism_admissibility.yaml   |   0
 {eval => run}/configs/compare_mechanisms.yaml      |   0
 {eval => run}/configs/compare_otm.yaml             |   0
 {eval => run}/configs/compare_otm_control.yaml     |   0
 {eval => run}/configs/compare_rl.yaml              |   0
 {eval => run}/configs/compare_sampled_targets.yaml |   0
 {eval => run}/configs/compare_synthetic_depth.yaml |   0
 {eval => run}/configs/compare_systems.yaml         |   0
 {eval => run}/configs/compare_tdm.yaml             |   0
 {eval => run}/configs/compare_vas.yaml             |   0
 {eval => run}/configs/compare_zoomeye_llava.yaml   |   0
 {eval => run}/configs/compare_zoomeye_qwen3.yaml   |   0
 {eval => run}/configs/data_validate.yaml           |   0
 {eval => run}/configs/descent_adaptive.yaml        |   4 +-
 {eval => run}/configs/descent_adaptive_maxsim.yaml |   4 +-
 {eval => run}/configs/descent_budget_sweep.yaml    |   4 +-
 {eval => run}/configs/descent_controls.yaml        |   4 +-
 {eval => run}/configs/descent_mechanisms.yaml      |   4 +-
 {eval => run}/configs/descent_router.yaml          |   4 +-
 {eval => run}/configs/descent_smoke.yaml           |   4 +-
 {eval => run}/configs/descent_tdm_paper.yaml       |   4 +-
 {eval => run}/configs/fit_all_smoke.yaml           |   0
 {eval => run}/configs/fit_image.yaml               |   0
 {eval => run}/configs/fit_smoke.yaml               |   0
 {eval => run}/configs/rerank_adaptive.yaml         |   0
 {eval => run}/configs/rerank_canonical.yaml        |   0
 {eval => run}/configs/rerank_exhaustive.yaml       |   0
 {eval => run}/configs/rerank_smoke.yaml            |   0
 {eval => run}/configs/rerank_visited.yaml          |   0
 {eval => run}/configs/text_cache_adapted.yaml      |   0
 {eval => run}/configs/text_cache_clip.yaml         |   0
 {eval => run}/configs/text_cache_georsclip.yaml    |   0
 {eval => run}/configs/text_cache_openclip.yaml     |   0
 {eval => run}/configs/text_cache_remoteclip.yaml   |   0
 {eval => run}/configs/text_cache_siglip2.yaml      |   0
 {eval => run}/configs/text_compare_otm_s74.yaml    |   0
 {eval => run}/configs/text_compare_rl_s74.yaml     |   0
 .../configs/text_descent_ablation_s74.yaml         |   4 +-
 .../configs/text_descent_adaptive_s74.yaml         |   4 +-
 .../configs/text_descent_gallery_s74.yaml          |   4 +-
 {eval => run}/configs/text_descent_tower_s74.yaml  |   4 +-
 {eval => run}/configs/text_rerank_gallery_s74.yaml |   0
 {eval => run}/configs/text_subset_s74.yaml         |   0
 {eval => run}/descent.py                           |   6 +-
 {eval => run}/fit.py                               |   4 +-
 {eval => run}/rerank.py                            |   6 +-
 tests/fixtures/descent_presets.json                |  28 +-
 tests/fixtures/resolved_configs.json               | 282 ++++++++++-----------
 tests/gates.py                                     |   4 +-
 tests/integration/test_numbers_gate.py             |  12 +-
 tests/smoke/test_cli.py                            |  16 +-
 tests/smoke/test_environment.py                    |   8 +-
 tests/smoke/test_stage_chain.py                    |  22 +-
 tests/unit/test_bundle.py                          |   4 +-
 tests/unit/test_cache.py                           |   2 +-
 tests/unit/test_cache_encoding.py                  |   8 +-
 tests/unit/test_comparison_contracts.py            |  14 +-
 tests/unit/test_config.py                          |  20 +-
 tests/unit/test_data_stages.py                     |   4 +-
 tests/unit/test_descent.py                         |  43 ++--
 tests/unit/test_figures.py                         |   8 +-
 tests/unit/test_fit.py                             |   2 +-
 tests/unit/test_manifest.py                        |  19 +-
 tests/unit/test_maxsim.py                          |   4 +-
 tests/unit/test_otm.py                             |   2 +-
 tests/unit/test_qualitative.py                     |   4 +-
 tests/unit/test_reports.py                         |  14 +-
 tests/unit/test_rerank.py                          |  10 +-
 tests/unit/test_resolved_configs.py                |  24 +-
 tests/unit/test_rl_pointer.py                      |   2 +-
 tests/unit/test_search.py                          |   2 +-
 tests/unit/test_shareable.py                       |  14 +-
 tests/unit/test_systems.py                         |   2 +-
 tests/unit/test_tables.py                          |   4 +-
 tests/unit/test_text_config.py                     |  28 +-
 tests/unit/test_text_reports.py                    |   2 +-
 tests/unit/test_verification.py                    |  11 +-
 tests/unit/test_zoomeye.py                         |  14 +-
 train/export.py                                    |   2 +-
 train/train.py                                     |   2 +-
 {envs/zoomeye => zoomeye_runtime}/README.md        |   2 +-
 {envs/zoomeye => zoomeye_runtime}/pyproject.toml   |   0
 176 files changed, 767 insertions(+), 662 deletions(-)
```

## 10. Final literal repository state

```sh
git status --porcelain
```

```text
```

```sh
git log --oneline -6
```

```text
e4b64ef Rename comparison specs and descent policies
fbe7282 Reorganize execution and publication paths
ccfa31b Package descent and rerank stages
b2cdc1f Move configuration modules into their packages
ed28c4a Exempt the operator handoff notes from the machine-path test
71e0d73 Keep the codex worker launcher with the handoff
```

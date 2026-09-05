# Paper artifacts

The tracked `paper/submitted/` directory is the submitted snapshot. Publication builds write the same layout below `$GEODIVE_RESULTS_ROOT/paper/artifacts/`. Rebuilding it requires a supplied GeoDIVE artifact/reference bundle. Unpack the bundle at `$GEODIVE_DATA_ROOT`; `paper/configs/tables.yaml` names the exact `results_pull/`, `results/`, and `figures/` paths, including nine `results_pull/rl_pointer_v4/cell_s*_f*.records.npz` files.

Run the publication stages from the repository root in this order:

```bash
uv run python paper/tables.py --config paper/configs/tables.yaml --dry-run
uv run python paper/qualitative.py --config paper/configs/qualitative.yaml --dry-run
uv run python paper/figures.py --config paper/configs/figures.yaml --dry-run
uv run python paper/verify.py --config paper/configs/verify.yaml --dry-run
```

Remove `--dry-run` only after the bundle and qualitative image sources are present. The figure stage follows qualitative because M-F4 consumes the exported cases. Poppler's `pdftoppm` executable must be on `PATH` for figure comparison.

The submitted profile is the default. See [Camera-ready profile](#camera-ready-profile) for the complete camera-ready build and verification procedure.

| Stage | Needs | Writes | Rough cost |
|---|---|---|---|
| Tables | Every profile-required `bundle_inputs` path, relative to `$GEODIVE_DATA_ROOT`, plus the hand-frozen `paper/artifacts/inputs/s_f4_money_traversal.json` and `paper/artifacts/inputs/m_f4_qualitative.json` in the results root | `$GEODIVE_RESULTS_ROOT/paper/artifacts` | Seconds to minutes |
| Camera-ready tables | Table outputs and the full external bundle, including the S-T9 exact-cap input | `$GEODIVE_RESULTS_ROOT/paper/artifacts` | Seconds to minutes |
| Qualitative | Tracked case manifest at `paper/submitted/inputs/m_f4_qualitative.json` plus winner, elite, and ordered tile roots under `$GEODIVE_DATA_ROOT/results_pull/`; the first root containing a tile wins | `$GEODIVE_RESULTS_ROOT/qualitative/cases` | Minutes |
| Figures | Generated paper manifest and qualitative cases, inputs under `$GEODIVE_DATA_ROOT/results_pull/`, the two CSVs under `paper/assets/data`, frozen reference PDFs, and `pdftoppm` | `$GEODIVE_RESULTS_ROOT/figures/rendered` | Minutes |
| Verify | Generated artifacts, source tree, and lock; the camera-ready profile also requires the rendered figure manifest and PDFs | `$GEODIVE_RESULTS_ROOT/verify/report.json` | Seconds to minutes |

The table stage checks the complete source bundle before aggregation and reports missing paths as one `paper source bundle` error.

External bundle summaries use source-specific schemas. Current run summaries store retrieval tables under `metrics.table` and are not drop-in replacements; no general translator is shipped.

The qualitative stage exports the case ids selected by the configured manifest. Case mining is available through the library.

## Path bases

Config fields use field-specific bases. Root-qualified values are resolved while loading, and explicit absolute paths stay absolute.

| Fields | Configured path form | Base |
|---|---|---|
| Table `bundle_inputs.*` | Relative bundle path | `$GEODIVE_DATA_ROOT` |
| Generated publication outputs | Relative output path | `$GEODIVE_RESULTS_ROOT` |
| Qualitative winner, elite, and tile roots | `data:results_pull/...` | `$GEODIVE_DATA_ROOT/results_pull/` |
| Qualitative reviewed case manifest | `paper/submitted/inputs/m_f4_qualitative.json` | Repository root |
| Figure result and traversal roots | `data:results_pull/...` | `$GEODIVE_DATA_ROOT/results_pull/` |
| Figure qualitative cases | `results:qualitative/cases` | `$GEODIVE_RESULTS_ROOT` |
| Figure input manifest, custody manifest, and references | `results:paper/artifacts/...` | `$GEODIVE_RESULTS_ROOT` |
| Figure corpus inputs | `paper/assets/data/...` | Repository root |

Unqualified qualitative source and figure result paths use `$GEODIVE_RESULTS_ROOT`.
Unqualified figure manifest, corpus, and reference paths use the repository root.

These namespaces are distinct:

| Form | Meaning |
|---|---|
| `results/<run>` | Source label embedded inside an external artifact. |
| `results:<path>` | Deployment prefix resolved below `$GEODIVE_RESULTS_ROOT`. |
| `data:<path>` | Deployment prefix resolved below `$GEODIVE_DATA_ROOT`. |
| `results_pull/<path>` | Bundle path resolved below `$GEODIVE_DATA_ROOT`. |

[`paper/configs/tables.yaml`](configs/tables.yaml) and the generated `$GEODIVE_RESULTS_ROOT/paper/artifacts/manifest.json` are authoritative for bundle locations.

The figure and qualitative recipes require these directories below `$GEODIVE_DATA_ROOT/results_pull/`:

| Directory | Required contents |
|---|---|
| `unified/` | `budget_sweep.json`, `adaptive_maxsim.json`, `rerank_lowhigh_maxsim_cells.json`, `size_stratified_policy.json`, `rerank_all_arms/summary.json` |
| `crop_v3/` | `exhaustive_maxsim.json`, `true_blom_calibration.json`, `policy_table_v1.csv` |
| `policy_fullgrid/` | `otm_fullgrid.json` |
| `text_probe/` | `gallery_s74_ext.json`, `otm_text_s74_ext.json`, `rlp_text_s74.json`, `adaptive_s74.json` |
| `qual_cases/` | `traversals.json`, `tiles/` |
| `qual_wins_bulk/` | `wins_summary.json`, `tiles/`, `true_crops/` |
| `qual_elite/` | `elite_transitions.json`, `tiles/` |

The figure recipe uses tile roots in winner then case order. The qualitative recipe adds the elite tile root last.

## Artifact directories

| Directory | Role |
|---|---|
| `inputs/` | Normalized stage results consumed by table emitters and ledgers. |
| `tables/` and `ledgers/` | Outputs generated for the submitted snapshot. |
| `reference_tables/` and `reference_ledgers/` | Frozen copies used by the verification. |
| `reference_tables_camera_ready/` | Frozen camera-ready table copies used by the camera-ready verification. |
| `reference_ledgers_camera_ready/` | Frozen camera-ready ledger copies used by the camera-ready verification. |
| `reference_figures/` | Frozen submitted figure PDFs. |
| `submitted_values/` | Frozen literal values used by table checks. |
| `sources.json` | Source field of every prose number and profile flag in the snapshot |

The generated and reference table/ledger pairs are byte-identical requirements of the submitted snapshot. `tables.yaml` and `verify.yaml` select the submitted pair; `tables_camera_ready.yaml` and `verify_camera_ready.yaml` select the camera-ready pair.

The [artifact map](#paper-artifact-map) maps public ids, file stems, and TeX labels.

Keep normal table and figure builds under the usual results directory. Running `paper/tables.py` with `GEODIVE_RESULTS_ROOT="$PWD"` writes the ignored `paper/artifacts/` output directory in this checkout; it does not write the tracked snapshot.

## Submitted verification

Verification of the tracked submitted snapshot needs no external bundle. Seed a separate results root from `paper/submitted/` and keep the data root empty:

```bash
paper_data="$(mktemp -d)"
paper_results="$(mktemp -d)"
mkdir -p "$paper_results/paper"
cp -R paper/submitted "$paper_results/paper/artifacts"
GEODIVE_DATA_ROOT="$paper_data" GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run python paper/verify.py --config paper/configs/verify.yaml \
  --output "$paper_results/report.json"
```

This verification validates the tracked artifact identities, tables, and figures, and records source-tree, configuration, and lock-file digests. An entirely unmounted external data bundle is optional; once its data root is populated, every recorded-available external source must still exist with its recorded identity. Cache replay, record replay, checkpoint loading, and GPU traversal are outside the required checks.

## Camera-ready profile

The submitted profile is the default. A camera-ready build requires the full external bundle, including the current-cache S-T9 `mechanism_exact_cap` artifact. Seed the results root from the tracked snapshot, then build tables, camera-ready tables, qualitative cases, and figures before verification. The tracked submitted snapshot alone cannot pass the camera-ready verification. Camera-ready source availability is informational in the submitted profile and mandatory in the camera-ready profile.

```bash
paper_results="$(mktemp -d)"
mkdir -p "$paper_results/paper"
cp -R paper/submitted "$paper_results/paper/artifacts"
GEODIVE_DATA_ROOT=<bundle> GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run --locked --no-sync python paper/tables.py --config paper/configs/tables.yaml --overwrite
GEODIVE_DATA_ROOT=<bundle> GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run --locked --no-sync python paper/tables.py --config paper/configs/tables_camera_ready.yaml --overwrite
GEODIVE_DATA_ROOT=<bundle> GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run --locked --no-sync python paper/qualitative.py --config paper/configs/qualitative.yaml --overwrite
GEODIVE_DATA_ROOT=<bundle> GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run --locked --no-sync python paper/figures.py --config paper/configs/figures.yaml --overwrite
GEODIVE_DATA_ROOT=<bundle> GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run --locked --no-sync python paper/verify.py --config paper/configs/verify_camera_ready.yaml
```

## Paper artifact map

The tracked [manifest](submitted/manifest.json) records these producers. Public ids use uppercase hyphenated prefixes while file stems use lowercase underscores: `M-T` is a main-paper table, `S-T` a supplementary table or ledger, `M-F` a main-paper figure, and `S-F` a supplementary figure.

| Paper id | Producer config | Output | Paper/TeX label |
|---|---|---|---|
| M-T1 | `paper/configs/tables.yaml` | `inputs/m_t1_ablation.json`, `tables/tab_ablation_joint.tex` | `tab:router` |
| M-T2 | `paper/configs/tables.yaml` | `inputs/m_t2_rerank.json`, `tables/tab_rerank.tex` | `tab:rerank` |
| M-T3 | `paper/configs/tables.yaml` | `inputs/m_t3_size_strata.json`, `ledgers/m_t3.json` | ledger only |
| S-T1 | `paper/configs/tables.yaml` | `inputs/s_t1_text_grid.json`, `ledgers/s_t1.json` | ledger only |
| S-T2 | `paper/configs/tables.yaml` | `inputs/s_t2_text_encoders.json`, `tables/supp_tab_text_encoders.tex` | `tab:text-towers` |
| S-T3 | `paper/configs/tables.yaml` | `inputs/s_t3_image_encoders.json`, `tables/supp_tab_encoders.tex` | `tab:encoders` |
| S-T4 | `paper/configs/tables.yaml` | `inputs/s_t4_strata.json`, `tables/supp_tab_strata.tex` | `tab:strata` |
| S-T5 | `paper/configs/tables.yaml` | `inputs/s_t5_main_full.json`, `tables/supp_tab_main_full.tex` | `tab:main-full` |
| S-T6 | `paper/configs/tables.yaml` | `inputs/s_t6_blom.json`, `ledgers/s_t6.json` | ledger only |
| S-T7 | `paper/configs/tables.yaml` | `inputs/s_t7_zoomeye.json`, `ledgers/s_t7.json` | ledger only |
| S-T8 | `paper/configs/tables.yaml` | `inputs/s_t8_policies.json`, `ledgers/s_t8.json` | ledger only |
| S-T9 | `paper/configs/tables.yaml` | `inputs/s_t9_mechanisms.json`, `ledgers/s_t9.json` | ledger only |
| S-T10 | `paper/configs/tables.yaml` | `inputs/s_t10_synthetic_depth.json`, `ledgers/s_t10.json` | ledger only |

Table outputs are below `$GEODIVE_RESULTS_ROOT/paper/artifacts/`. Figure rendering and frozen comparison inputs use separate paths:

| Paper id | Producer config | Rendered output | Frozen comparison input | Paper/TeX label |
|---|---|---|---|---|
| M-F1 | `paper/configs/figures.yaml` | `figures/rendered/hierarchical_search.pdf` | `paper/submitted/reference_figures/m_f1.pdf` | `fig:descent-trace` |
| M-F2 | `paper/configs/figures.yaml` | `figures/rendered/geodive_arch.pdf` | `paper/submitted/reference_figures/m_f2.pdf` | `fig:architecture-bound` |
| M-F3 | `paper/configs/figures.yaml` | `figures/rendered/pareto_pair.pdf` | `paper/submitted/reference_figures/m_f3.pdf` | `fig:pareto`, `fig:pareto-text` |
| M-F4 | `paper/configs/figures.yaml` | `figures/rendered/qualitative_traversal.pdf` | `paper/submitted/reference_figures/m_f4.pdf` | `fig:qualitative-traversal` |
| M-F5 | `paper/configs/figures.yaml` | `figures/rendered/rerank_frontier.pdf` | `paper/submitted/reference_figures/m_f5.pdf` | `fig:rerank-frontier` |
| S-F1 | `paper/configs/figures.yaml` | `figures/rendered/corpus_map_quadtree.pdf` | `paper/submitted/reference_figures/s_f1.pdf` | `fig:corpus-map` |
| S-F2 | `paper/configs/figures.yaml` | `figures/rendered/capability.pdf` | `paper/submitted/reference_figures/s_f2.pdf` | `fig:caption-example` |
| S-F3 | `paper/configs/figures.yaml` | `figures/rendered/order_stats.pdf` | `paper/submitted/reference_figures/s_f3.pdf` | `fig:order-stats` |
| S-F4 | `paper/configs/figures.yaml` | `figures/rendered/money_traversal.pdf` | `paper/submitted/reference_figures/s_f4.pdf` | `fig:money-traversal` |

M-F4 consumes the cases produced by `paper/configs/qualitative.yaml`. S-F4 uses
`geodive.publication.renderers.budgeted_traversal`; its serialized display filename is
`money_traversal.pdf`, and its custody input is `s_f4_money_traversal`.
`geodive.publication.assets.FIGURE_DISPLAY_FILES` maps paper figure ids to display filenames, while
`geodive.publication.figure_config.FIGURE_MACHINE_IDS` contains the ids accepted by the figure recipe.

## Verify

The verifier reads generated artifacts from `$GEODIVE_RESULTS_ROOT/paper/artifacts/`. A fresh clone has no `paper/artifacts/` until a build writes it or a seed creates it. When `GEODIVE_RESULTS_ROOT` is unset, it defaults to `$GEODIVE_DATA_ROOT/results`, not the checkout.

To verify the tracked snapshot, seed a separate results root from `paper/submitted/` and keep the data root empty so it does not represent a mounted external reference bundle:

```bash
paper_data="$(mktemp -d)"
paper_results="$(mktemp -d)"
mkdir -p "$paper_results/paper"
cp -R paper/submitted "$paper_results/paper/artifacts"
GEODIVE_DATA_ROOT="$paper_data" GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run python paper/verify.py --config paper/configs/verify.yaml \
  --output "$paper_results/report.json"
```

It compares artifact identities, table cells, tables, and figures inside the
seeded snapshot and records source-tree, configuration, and lock-file digests.
Contributor size limits are enforced by the development test suite. The verifier
exits non-zero on any published-artifact mismatch.

## Figure verification and lineage

The report recipe's `profile` selects the figure check. Submitted verification checks the frozen PDF
inventory and recorded identities without an external bundle. Camera-ready verification certifies the
fresh rendering against the frozen references using `$GEODIVE_RESULTS_ROOT/figures/rendered/figure_manifest.json`.
It requires every asset configured in `paper/configs/figures.yaml`, its rendered PDF, and a numeric
`structural_score` between the recipe's `render_tolerances.structural_minimum` and one. The figure stage
computes these scores against the frozen reference PDFs. Verification reads the recorded scores,
includes them in its check details, and reports the count as `rendered figures`.
Both publication profiles permit the unresolved source fields
`S-P2: learned_stop.encode_range` and `S-P4: continental_tile_counts`; any additional unresolved
field fails verification.

`geodive.publication.lineage.lineage_rows()` links each paper asset to its normalized inputs, bundle
keys, and producing recipe. `BUNDLE_SOURCES` maps a bundle key directly to its recipe path; an empty
path marks an external source whose consumed payload or file family has no shipped writer. A matching
experiment name alone does not establish a producer: the emitted record columns, arm names, and summary
fields must support the paper reader. Bundle filenames can differ from recipe output filenames.
For `main_controls`, the recipe supplies `cascade_cv.json`; `subsample_cv.json` and
`coarse_level_cv.json` are external members of the same directory input.
The manifest has one producer slot per asset. U-5 names the router recipe; its lineage rows identify
the separate budget-sweep and adaptive recipes. U-1 and U-3 name the training and text-gallery recipes,
whose summaries require source-specific formatting to supply their bundle inputs.
`geodive.publication.inputs` loads report records and resolves bundle
paths. `geodive.publication.assets.TABLE_EMITTER_INPUTS` maps each table emitter to its normalized
input, and `FIGURE_FILENAMES` maps machine figure ids to output filenames.

## Additional comparisons

The `systems.paper`, `adapter_overlap.paper`, and `synthetic_depth.paper` presets are implemented in
`geodive/comparisons/studies/` and operate on recorded timings, external record populations, or
generated forests.

- `systems.paper` (`run/configs/compare_systems.yaml`) combines recorded traversal and ANN query
  timings with a newly timed exhaustive matrix multiplication. The exhaustive samples are whole-batch
  durations divided by the query count, so their percentiles describe batch-average throughput rather
  than per-query latency. `ann_query_seconds.json` holds FAISS CPU (`IndexIVFFlat`, `IndexHNSWFlat`)
  query timings measured outside this repository.
- `adapter_overlap.paper` (`run/configs/compare_adapter_overlap.yaml`) compares matched canonical and
  held-out record populations and reads `_systems_measurements_heldout_pool` from the pool JSON.
  Distributional records keep their requested budget percentage during selection.
  `train/config_heldout_overlap.yaml` trains the held-out-overlap adapter; the comparison consumes
  record files rather than that checkpoint, so no cache or descent recipe links the two.
- `synthetic_depth.paper` (`run/configs/compare_synthetic_depth.yaml`) is an explanatory experiment on
  generated forests. Its `size_lift` arm adds calibrated constants per level and does not run a
  learned bound head.

`run/configs/rerank_canonical.yaml` records the published four-arm rerank (`sizeaware`, `cosine`,
`direct_pinball`, `oracle`). Its adaptive source supplies only `sizeaware` and `direct_pinball`, so the
recipe documents that arm list and does not run as written; `rerank_visited.yaml` is the runnable
visited-set rerank.

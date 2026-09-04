# Paper artifacts

The tracked `paper/submitted/` directory is the submitted snapshot. Publication builds write the same layout below `$GEODIVE_RESULTS_ROOT/paper/artifacts/`. Rebuilding it requires the external GeoDIVE artifact/reference bundle described in the root README. Unpack the bundle at `$GEODIVE_DATA_ROOT`; `paper/configs/tables.yaml` names the exact `results_pull/`, `results/`, and `figures/` paths, including nine `results_pull/rl_pointer_v4/cell_s*_f*.records.npz` files.

Run the publication stages from the repository root in this order:

```bash
uv run --locked --no-sync python paper/tables.py --config paper/configs/tables.yaml --dry-run
uv run --locked --no-sync python paper/qualitative.py --config paper/configs/qualitative.yaml --dry-run
uv run --locked --no-sync python paper/figures.py --config paper/configs/figures.yaml --dry-run
uv run --locked --no-sync python paper/verify.py --config paper/configs/verify.yaml --dry-run
```

Remove `--dry-run` only after the bundle and qualitative image sources are present. The figure stage follows qualitative because M-F4 consumes the exported cases. Poppler's `pdftoppm` executable must be on `PATH` for figure comparison.

The submitted profile is the default. See [Camera-ready profile](#camera-ready-profile) for the complete camera-ready build and verification procedure.

| Stage | Needs | Writes | Rough cost |
|---|---|---|---|
| Tables | Every profile-required `bundle_inputs` path, relative to `$GEODIVE_DATA_ROOT`, plus the hand-frozen `paper/artifacts/inputs/s_f4_money_traversal.json` and `paper/artifacts/inputs/m_f4_qualitative.json` in the results root | `$GEODIVE_RESULTS_ROOT/paper/artifacts` | Seconds to minutes |
| Qualitative | Tracked case manifest at `paper/submitted/inputs/m_f4_qualitative.json` plus configured winner, elite, and ordered tile roots; the first root containing a tile wins | `$GEODIVE_RESULTS_ROOT/qualitative/cases` | Minutes |
| Figures | Generated paper manifest, qualitative cases, result directories, the two CSVs under `paper/assets/data`, reference PDFs, and `pdftoppm` | `$GEODIVE_RESULTS_ROOT/figures/rendered` | Minutes |
| Verify | Generated artifacts, source tree, and lock | `$GEODIVE_RESULTS_ROOT/verify/gate.json` | Seconds to minutes |

The table stage checks the complete source bundle before aggregation and reports missing paths as one `paper source bundle` error.

External bundle summaries use legacy source-specific schemas. Current run summaries store retrieval tables under `metrics.table` and are not drop-in replacements; no general translator is shipped.

The qualitative stage exports reviewed qualitative cases from the configured manifest. Case mining is a library utility; this public stage exports ids already selected in the reviewed manifest.

## Path bases

Config fields use field-specific bases. Root-qualified values are resolved while loading, and explicit absolute paths stay absolute.

| Fields | Base for an unqualified relative value |
|---|---|
| Table `bundle_inputs.*` | `$GEODIVE_DATA_ROOT` |
| Generated publication outputs | `$GEODIVE_RESULTS_ROOT` |
| Qualitative winner, elite, and tile roots | `$GEODIVE_RESULTS_ROOT` |
| Qualitative reviewed case manifest | Repository root |
| Figure case manifests, corpus inputs, static inputs, references, and configured repository assets | Repository root or the explicitly configured root |

These namespaces are distinct:

| Form | Meaning |
|---|---|
| `results/<run>` | Historical source label embedded inside an external artifact. |
| `results:<path>` | Deployment prefix resolved below `$GEODIVE_RESULTS_ROOT`. |
| `results_pull/<path>` | Bundle path resolved below `$GEODIVE_DATA_ROOT`. |

[`paper/configs/tables.yaml`](configs/tables.yaml) and the generated `$GEODIVE_RESULTS_ROOT/paper/artifacts/manifest.json` are authoritative for bundle locations.

## Artifact directories

| Directory | Role |
|---|---|
| `inputs/` | Normalized stage results consumed by table emitters and ledgers. |
| `tables/` and `ledgers/` | Outputs generated for the submitted snapshot. |
| `reference_tables/` and `reference_ledgers/` | Frozen copies used by the verification gate. |
| `reference_tables_camera_ready/` | Frozen camera-ready table copies used by the camera-ready gate. |
| `reference_ledgers_camera_ready/` | Frozen camera-ready ledger copies used by the camera-ready gate. |
| `reference_figures/` | Frozen submitted figure PDFs. |
| `submitted_values/` | Frozen literal values used by table checks. |
| `PROVENANCE.json` | Tracked provenance for the submitted artifact snapshot. |

The generated and reference table/ledger pairs are byte-identical requirements of the submitted snapshot. `tables.yaml` and `verify.yaml` select the submitted pair; `tables_camera_ready.yaml` and `verify_camera_ready.yaml` select the camera-ready pair.

The [root artifact-id legend](../README.md#paper-artifact-map) maps public ids, file stems, and TeX labels.

Keep normal table and figure builds under the usual results directory. Running `paper/tables.py` with `GEODIVE_RESULTS_ROOT="$PWD"` writes the ignored `paper/artifacts/` output directory in this checkout; it does not write the tracked snapshot.

## Submitted verification

Verification of the tracked submitted snapshot needs no external bundle. Seed a separate results root from `paper/submitted/` and keep the data root empty:

```bash
paper_data="$(mktemp -d)"
paper_results="$(mktemp -d)"
mkdir -p "$paper_results/paper"
cp -R paper/submitted "$paper_results/paper/artifacts"
GEODIVE_DATA_ROOT="$paper_data" GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run --locked --no-sync python paper/verify.py --config paper/configs/verify.yaml \
  --output "$paper_results/gate.json"
```

This gate validates the tracked artifact identities, tables, and figures, and records source-tree, configuration, and lock-file digests. An entirely unmounted external data bundle is optional; once its data root is populated, every recorded-available external source must still exist with its recorded identity. Cache replay, record replay, checkpoint loading, and GPU traversal are outside the required gate checks.

## Camera-ready profile

The submitted profile is the default. A camera-ready build uses `tables_camera_ready.yaml` and `verify_camera_ready.yaml`, first builds `tables.yaml` in the same results root, and requires the full external bundle. It also requires the current-cache S-T9 `mechanism_exact_cap` artifact. The tracked submitted snapshot alone cannot pass the camera-ready gate. Camera-ready source availability is informational in the submitted profile and mandatory in the camera-ready profile.

```bash
paper_results="$(mktemp -d)"
mkdir -p "$paper_results/paper"
cp -R paper/submitted "$paper_results/paper/artifacts"
GEODIVE_DATA_ROOT=<bundle> GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run --locked --no-sync python paper/tables.py --config paper/configs/tables.yaml --overwrite
GEODIVE_DATA_ROOT=<bundle> GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run --locked --no-sync python paper/tables.py --config paper/configs/tables_camera_ready.yaml --overwrite
GEODIVE_DATA_ROOT=<bundle> GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run --locked --no-sync python paper/verify.py --config paper/configs/verify_camera_ready.yaml
```

Editable figure sources are archived outside this tree. `paper/submitted/static_manifest.json` records their checksums and archive paths; restored files below `paper/assets/static/` are checked before use.

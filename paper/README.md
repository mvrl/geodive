# Paper artifacts

The tracked `paper/artifacts/` directory is the submitted snapshot. Rebuilding it requires the external GeoDIVE artifact/reference bundle described in the root README. Unpack the bundle at `$GEODIVE_DATA_ROOT`; `paper/configs/tables.yaml` names the exact `results_pull/`, `results/`, and `figures/` paths, including nine `results_pull/rl_pointer_v4/cell_s*_f*.records.npz` files.

Run the publication stages from the repository root in this order:

```bash
uv run --locked --no-sync python paper/tables.py --config paper/configs/tables.yaml --dry-run
uv run --locked --no-sync python paper/qualitative.py --config paper/configs/qualitative.yaml --dry-run
uv run --locked --no-sync python paper/figures.py --config paper/configs/figures.yaml --dry-run
uv run --locked --no-sync python paper/verify.py --config paper/configs/verify.yaml --dry-run
```

Remove `--dry-run` only after the bundle and qualitative image sources are present. The figure stage follows qualitative because M-F4 consumes the exported cases. Poppler's `pdftoppm` executable must be on `PATH` for figure comparison.

| Stage | Needs | Writes | Rough cost |
|---|---|---|---|
| Tables | Every required `bundle_inputs` path below `$GEODIVE_DATA_ROOT` | `$GEODIVE_RESULTS_ROOT/paper/artifacts` | Seconds to minutes |
| Qualitative | Tracked case manifest plus winner, elite, and tile sources below `$GEODIVE_DATA_ROOT/references/qualitative` | `$GEODIVE_RESULTS_ROOT/qualitative/cases` | Minutes |
| Figures | Generated paper manifest, qualitative cases, result directories, CSV assets, reference PDFs, and `pdftoppm` | `$GEODIVE_RESULTS_ROOT/figures/rendered` | Minutes |
| Verify | Generated artifacts, source tree, and lock | `$GEODIVE_RESULTS_ROOT/verify/gate.json` | Seconds to minutes |

The table stage checks the complete source bundle before aggregation and reports missing paths as one `paper source bundle` error.

## Artifact directories

| Directory | Role |
|---|---|
| `inputs/` | Normalized stage results consumed by table emitters and ledgers. |
| `tables/` and `ledgers/` | Outputs generated for the submitted snapshot. |
| `reference_tables/` and `reference_ledgers/` | Frozen copies used by the verification gate. |
| `reference_figures/` | Frozen submitted figure PDFs. |
| `submitted_values/` | Frozen literal values used by table checks. |

The generated and reference table/ledger pairs are byte-identical in the submitted snapshot because that snapshot passed its gate.

Keep normal table and figure builds under the usual results directory. Running `paper/tables.py` with `GEODIVE_RESULTS_ROOT="$PWD"` would target the tracked snapshot in this checkout.

## Submitted verification

Verification of the tracked submitted snapshot needs no external bundle. The command sets the results root to the checkout because the snapshot lives at `paper/artifacts/`:

```bash
paper_scratch="$(mktemp -d)"
GEODIVE_DATA_ROOT="$paper_scratch" GEODIVE_RESULTS_ROOT="$PWD" \
  uv run --locked --no-sync python paper/verify.py --config paper/configs/verify.yaml \
  --output "$paper_scratch/gate.json"
```

The gate validates the tracked artifact identities, table cells, tables, figures, and source limits. It records available external sources but does not require them. It does not replay caches, records, checkpoint loading, or GPU traversal.

## Camera-ready profile

The submitted profile is the default. A camera-ready build uses `tables_camera_ready.yaml` and `verify_camera_ready.yaml`, first builds `tables.yaml` in the same results root, and requires the full external bundle. It also requires the current-cache S-T9 `mechanism_exact_cap` artifact. The tracked submitted snapshot alone cannot pass the camera-ready gate.

Editable figure sources are archived outside this tree. `paper/artifacts/static_manifest.json` records their checksums and archive paths; restored files below `paper/assets/static/` are checked before use.

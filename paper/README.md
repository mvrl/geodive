# Paper artifacts

The tracked `paper/artifacts/` directory is the submitted snapshot. Rebuilding it requires the external GeoDIVE paper source bundle, which is not included in this repository. Unpack that bundle at `$GEODIVE_DATA_ROOT` with the submitted-profile paths named by `paper/configs/tables.yaml` under the exact `results_pull/`, `results/`, and `figures/` trees; in particular, `results_pull/rl_pointer_v4` must contain nine `cell_s*_f*.records.npz` files. The camera-ready-only `mechanism_exact_cap` input may be absent from a submitted build.

Run the full pipeline from the repository root in this order, using dry-run until the bundle and qualitative image sources are present:

```bash
uv run --locked python paper/tables.py --config paper/configs/tables.yaml --dry-run
uv run --locked python paper/qualitative.py --config paper/configs/qualitative.yaml --dry-run
uv run --locked python paper/figures.py --config paper/configs/figures.yaml --dry-run
uv run --locked python paper/verify.py --config paper/configs/verify.yaml --dry-run
```

The submitted profile remains the default. Build and verify the camera-ready
profile with the tracked `tables_camera_ready.yaml` and
`verify_camera_ready.yaml` configs after first building `tables.yaml` into the
same results root; the camera-ready build consumes submitted-value artifacts.
It may move only the values produced by the declared camera-ready sources; its
tables and ledgers must still match the separately frozen camera-ready references
exactly.

| Stage | Needs | Writes | Rough cost |
|---|---|---|---|
| Tables | Every profile-required `bundle_inputs` path, relative to `$GEODIVE_DATA_ROOT`, plus the hand-frozen `paper/artifacts/inputs/s_f4_money_traversal.json` and `paper/artifacts/inputs/m_f4_qualitative.json` in the results root | `$GEODIVE_RESULTS_ROOT/paper/artifacts` | Seconds to minutes |
| Qualitative | Tracked case manifest plus winner, elite, and ordered tile roots below `$GEODIVE_DATA_ROOT/references/qualitative`; the first root containing a tile wins | `$GEODIVE_RESULTS_ROOT/qualitative/cases` | Minutes |
| Figures | Generated paper manifest, qualitative cases, result directories, the two CSVs under `paper/assets/data`, and reference PDFs | `$GEODIVE_RESULTS_ROOT/figures/rendered` | Minutes |
| Verify | Generated artifacts, source tree, and lock | `$GEODIVE_RESULTS_ROOT/verify/gate.json` | Seconds to minutes |

The table stage now fails before aggregation with a `paper source bundle` error that reports how many configured paths are missing. The figure stage follows qualitative because M-F4 consumes the exported cases.

Verification of the tracked submitted snapshot is runnable without the external source bundle:

```bash
paper_scratch="$(mktemp -d)"
GEODIVE_DATA_ROOT="$paper_scratch/data" GEODIVE_RESULTS_ROOT="$PWD" \
  uv run --locked python paper/verify.py --config paper/configs/verify.yaml \
  --output "$paper_scratch/gate.json"
```

This gate validates the tracked artifact identities, tables, and figures, and records source-tree, configuration, and lock-file digests. An entirely unmounted external data bundle is optional; once its data root is populated, every recorded-available external source must still exist with its recorded identity. It does not claim to replay caches, records, checkpoint loading, or GPU traversal; those checks are no longer labeled required.

`figures.py` needs the `figures` extra installed by the root setup command. A `camera_ready` build additionally needs the current-cache S-T9 artifact configured by `mechanism_exact_cap`. Missing inputs fail closed. The editable figure sources are not kept in the tree; `artifacts/static_manifest.json` records each one's checksum and the archive tag holding it, and the figure stage checks any that have been restored under `paper/assets/static`.

Verification counts only artifacts, literals, records, or cells whose actual and reference values were both visited. Zero comparisons fail rather than pass, every reference entry must have an actual counterpart, and every required check must finish with `pass`; `skip` is not a successful required-check result. An absent optional selection on both sides is reported as `not_applicable`, not as a zero-comparison pass.

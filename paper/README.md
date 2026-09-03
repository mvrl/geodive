# Paper artifacts

The paper folder builds tables, figures, qualitative exports, provenance, and verification output.

| File | Purpose |
|---|---|
| `tables.py` | Build normalized inputs, tables, ledgers, manifest, and provenance. |
| `figures.py` | Render or copy the nine publication figures and compare references. |
| `qualitative.py` | Mine or export qualitative retrieval cases. |
| `verify.py` | Run the local publication-bundle gate. |
| `configs/` | One YAML per paper task. |
| `artifacts/` | Compact submitted inputs, references, manifest, and provenance. |
| `assets/data/` | Small figure data tables. |
| `assets/static/` | Tracked static figure sources below the size limit. |

```bash
uv run --locked python paper/tables.py --config paper/configs/tables.yaml
uv run --locked python paper/figures.py --config paper/configs/figures.yaml
uv run --locked python paper/qualitative.py --config paper/configs/qualitative.yaml
uv run --locked python paper/verify.py --config paper/configs/verify.yaml
```

`figures.py` needs the `figures` extra, which `uv sync --locked --all-extras` installs. The default profile is `submitted`. A `camera_ready` build requires the current-cache S-T9 artifact configured by `mechanism_exact_cap`; its non-beam rows must include `method`, `reference`, and `enc_pct`. Missing inputs fail closed. Larger static sources stay external and are checked against `artifacts/static_manifest.json`.

Verification counts only artifacts, literals, records, or cells whose actual and reference values were both visited. Zero comparisons fail rather than pass, every reference entry must have an actual counterpart, and every required check must finish with `pass`; `skip` is not a successful required-check result. An absent optional selection on both sides is reported as `not_applicable`, not as a zero-comparison pass.

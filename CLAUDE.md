# Contributor contract

- Use uv only. Do not invoke pip, activate a virtual environment, export `PYTHONPATH`, or mutate `sys.path`.
- Keep reusable code under `geodive` and keep the scripts in `train`, `run`, and `paper` thin.
- Machine-check modules in `geodive`, `run`, `train`, `paper`, and `tools` at or below 800 lines and ordinary functions at or below 150 lines; `tests` and operator material are excluded, and no size exceptions are supported. Prefer one readable function to an artificial split.
- Format with `uvx ruff@0.12.11 format .` and lint with `uvx ruff@0.12.11 check .`; the configuration lives in `pyproject.toml` (120 columns), and both must be clean before a commit.
- Use one-sentence module docstrings and concise errors in the form `field: expected X, got Y`.
- Keep scientific choices in the per-experiment YAML. Scripts may expose only `--config`, `--output`, `--overwrite`, `--dry-run`, and, where meaningful, `--device` and `--seed`; the training script additionally exposes `--resume`.
- Use the shared atomic writer with mode `error`, `replace`, or `resume` for artifacts.
- Do not commit generated environments, caches, records, checkpoints, logs, rendered builds, or other runtime outputs.
- Do not place dates, job IDs, personal names, process history, or result claims in code or configuration.
- Preserve dataset, fold, seed-label, cost-basis, and record identities across stage boundaries.

Regenerate the resolved-config fixture with `uv run --locked --no-sync python tools/freeze_resolved_configs.py`.

## Producing the shareable branches

Two branches ship, both built from this one by `tools/make_shareable.py`, which
copies the tracked files and drops everything named by `tools/shareable_strip.txt`
and, for the submitted profile, by the builder's profile strip list. The tests,
fixtures and this file stay here.
The builder and its strip list are development-tree tools and do not ship.
`tools/config_inventory.py` does ship as the recipe inventory, but a published
tree cannot rebuild another published tree.

```bash
uv run --locked --no-sync python tools/make_shareable.py <dir>                          # geodive_submitted
uv run --locked --no-sync python tools/make_shareable.py <dir> --profile camera_ready   # geodive_camera_ready
```

The camera-ready tree carries both paper profiles under their explicit config
names. Its verification runs the paper chain against a results root seeded from the tracked
snapshot and a data root holding the results bundle:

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

The submitted tree is publishable once `uv sync --locked` and its import smoke
pass. The camera-ready tree additionally runs the full publication verification.

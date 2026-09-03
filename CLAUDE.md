# Contributor contract

- Use uv only. Do not invoke pip, activate a virtual environment, export `PYTHONPATH`, or mutate `sys.path`.
- Keep reusable code under `geodive` and keep the scripts in `train`, `eval`, and `paper` thin.
- Keep modules at or below 600 lines and ordinary functions at or below 60 lines.
- Use one-sentence module docstrings and concise errors in the form `field: expected X, got Y`.
- Keep scientific choices in the per-experiment YAML. Scripts may expose only `--config`, `--output`, `--overwrite`, `--dry-run`, and, where meaningful, `--device` and `--seed`.
- Use the shared atomic writer with mode `error`, `replace`, or `resume` for artifacts.
- Do not commit generated environments, caches, records, checkpoints, logs, rendered builds, or other runtime outputs.
- Do not place dates, job IDs, personal names, process history, or result claims in code or configuration.
- Preserve dataset, fold, seed-label, cost-basis, and record identities across stage boundaries.

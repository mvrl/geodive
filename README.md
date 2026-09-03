# GeoDIVE

GeoDIVE is a reproducible pipeline for hierarchical satellite-image retrieval with learned bounds, adaptive descent, and matched reranking.

## Install

Use Python 3.11 and uv for every environment operation:

```bash
cp envs/geodive.env.example envs/geodive.env
set -a
source envs/geodive.env
set +a
uv sync --locked --all-extras --group dev
```

`GEODIVE_DATA_ROOT` is required. Checkpoint and result roots default to directories beneath it.

## Quickstart

Each command validates one typed YAML schema. `--dry-run` prints the resolved plan without loading data or models, and `--preset NAME` selects a named preset before validation.

```bash
uv run --locked --no-sync geodive data --config configs/data.yaml --dry-run
uv run --locked --no-sync geodive train --config configs/train.yaml --dry-run
uv run --locked --no-sync geodive export-checkpoint --config configs/export_checkpoint.yaml --dry-run
uv run --locked --no-sync geodive cache --config configs/cache.yaml --dry-run
uv run --locked --no-sync geodive fit --config configs/fit.yaml --dry-run
uv run --locked --no-sync geodive descent --config configs/descent.yaml --dry-run
uv run --locked --no-sync geodive descent --config configs/descent.yaml --preset image.tdm_paper --dry-run
uv run --locked --no-sync geodive rerank --config configs/rerank.yaml --dry-run
uv run --locked --no-sync geodive compare --config configs/compare.yaml --dry-run
uv run --locked --no-sync geodive qualitative --config configs/qualitative.yaml --dry-run
uv run --locked --no-sync geodive report --config configs/report.yaml --dry-run
uv run --locked --no-sync geodive figures --config configs/figures.yaml --dry-run
uv run --locked --no-sync geodive verify --config configs/verify.yaml --dry-run
```

The pipeline flows from data preparation through training, checkpoint export, caching, fitting, descent, reranking, comparison, qualitative export, reporting, figure rendering, and verification. Large datasets, caches, checkpoints, and records remain outside the repository.

The default report and verification profile is `submitted`. It reproduces the submitted table cells, while changing the single `profile` value in `configs/report.yaml` and `configs/verify.yaml` to `camera_ready` selects the approved corrected bundle. Report publication needs `GEODIVE_UNIFIED_ROOT` when the unified inputs are not available at `results_pull/unified` beneath the data root.

## Testing

Run the portable suite without external reference artifacts:

```bash
uv run --locked --no-sync pytest -q
```

Run only the optional reference-artifact checks with:

```bash
GEODIVE_REFERENCE_ROOT=/path/to/reference uv run --locked --no-sync pytest -q -m reference
```

The reference root must contain `results/bound_cache/cropmid_final_dense20k.{npz,json}` and one complete router, budget, and mechanism bundle under `results_pull/unified/` or `results_pull/unified_*/`.

The portable suite checks schemas, algorithms, and synthetic stage execution. Paper-number validation is available only when the external reference artifacts are supplied.

## Package map

- `src/geodive/config.py`: strict stage schemas and environment-rooted paths.
- `src/geodive/io.py`: atomic artifacts, hashes, and validation.
- `src/geodive/records.py`: canonical records and external NPZ adapters.
- `src/geodive/protocol.py`: site folds and site-block bootstrap.
- `src/geodive/costs.py`: budget and compute-cost accounting.
- `src/geodive/rng.py`: deterministic fit seeds and reset hooks.
- `src/geodive/maxsim.py`: validated patch caches and three MaxSim universes.
- `src/geodive/rerank.py`: same-cohort plain and MaxSim replay with paired summaries.
- `src/geodive/stages/`: thin stage dispatchers.
- `configs/`: one validated configuration per pipeline stage.

See `docs/PIPELINE.md` and `docs/CONFIG.md` for the current contracts. GeoDIVE is licensed under Apache-2.0.

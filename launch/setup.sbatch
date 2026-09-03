#!/bin/bash
#SBATCH --job-name=geodive-setup
#SBATCH --output=logs/%x.out
#SBATCH --open-mode=append
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail
cd "${GEODIVE_REPO:-$SLURM_SUBMIT_DIR}"
uv sync --locked
uv run --locked --no-sync python -c "import geodive"

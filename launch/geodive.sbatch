#!/bin/bash
#SBATCH --job-name=geodive
#SBATCH --output=logs/%x.out
#SBATCH --open-mode=append
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --gres=gpu:1

set -euo pipefail
: "${SCRIPT:?SCRIPT is required}"
: "${CONFIG:?CONFIG is required}"
cd "${GEODIVE_REPO:-$SLURM_SUBMIT_DIR}"
uv run --locked --no-sync python "$SCRIPT" --config "$CONFIG"

#!/bin/bash
#SBATCH --job-name=geodive
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

set -euo pipefail
: "${STAGE:?STAGE is required}"
: "${CONFIG:?CONFIG is required}"
cd "${GEODIVE_REPO:-$SLURM_SUBMIT_DIR}"
uv run --locked --no-sync geodive "$STAGE" --config "$CONFIG"

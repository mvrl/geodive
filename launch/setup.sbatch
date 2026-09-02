#!/bin/bash
#SBATCH --job-name=geodive-setup
#SBATCH --output=logs/%x-%j.out
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail
cd "${GEODIVE_REPO:-$SLURM_SUBMIT_DIR}"
uv sync --locked --all-extras --group dev

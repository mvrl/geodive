#!/bin/bash
set -euo pipefail
repo="${GEODIVE_REPO:-$(pwd)}"
mkdir -p "$repo/logs"
cd "$repo"
exec sbatch "$@"

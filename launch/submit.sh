#!/bin/bash
set -euo pipefail
dry_run=false
if [[ "${1:-}" == "--dry-run" ]]; then
  dry_run=true
  shift
fi
repo="${GEODIVE_REPO:-$(pwd)}"
launcher="${1:-}"
if [[ -z "$launcher" || ! -f "$repo/$launcher" ]]; then
  echo "launcher: expected file under GEODIVE_REPO, got ${launcher:-empty}" >&2
  exit 2
fi
case "$launcher" in
  launch/geodive.sbatch)
    [[ -f "$repo/${SCRIPT:-}" ]] || {
      echo "SCRIPT: expected file under GEODIVE_REPO, got ${SCRIPT:-empty}" >&2
      exit 2
    }
    [[ -f "$repo/${CONFIG:-}" ]] || {
      echo "CONFIG: expected file under GEODIVE_REPO, got ${CONFIG:-empty}" >&2
      exit 2
    }
    ;;
  launch/zoomeye.sbatch)
    [[ "${ZOOMEYE_ENGINE:-}" == "llava" || "${ZOOMEYE_ENGINE:-}" == "qwen3" ]] || {
      echo "ZOOMEYE_ENGINE: expected llava or qwen3, got ${ZOOMEYE_ENGINE:-empty}" >&2
      exit 2
    }
    ;;
esac
bash -n "$repo/$launcher"
if $dry_run; then
  printf 'sbatch'
  printf ' %q' "$@"
  printf '\n'
  exit 0
fi
mkdir -p "$repo/logs"
cd "$repo"
exec sbatch "$@"

#!/bin/bash
#SBATCH --job-name=geodive_rl_onecell
#SBATCH --account=bdbl-tgirails
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=/projects/bdbk/hiqbal/geodive_lean_rlcheck/slurm_logs/rl_onecell.%j.out
#
# Prepared 2026-09-03 by Marshal II. NOT LAUNCHED - awaiting the coordinator's go.
# Purpose: the single-cell A/B that decides whether the lean RL rewrite reproduces the
# reference once fixrl restores the sampler derivation and the tie-target rule.
# Scope: one seed x one fold (s0f0). Reference cost for s0f0 was 2:50:04 on an H100,
# so ~3 GPU-h; the 6 h limit is margin, not an estimate.
# Runs from a FRESH deploy of the merged lean tree, NOT from geodive_lean_src.
set -euo pipefail

module load python/3.11.14 cuda/12.8.1
export UV_CACHE_DIR=/projects/bdbk/hiqbal/.uv_cache
export GEODIVE_DATA_ROOT=/projects/bdbk/hiqbal/geodive_data
export GEODIVE_CKPT_ROOT=/projects/bdbk/hiqbal/geodive_ckpt
export GEODIVE_RESULTS_ROOT=/projects/bdbk/hiqbal/geodive_results

DEPLOY=/projects/bdbk/hiqbal/geodive_lean_rlcheck
cd "$DEPLOY"
NAME=rl_pointer.onecell_s0f0
LOG=slurm_logs/$NAME.$SLURM_JOB_ID.stage.log
OUT=$GEODIVE_RESULTS_ROOT/compare/$NAME.json
CFG=slurm_logs/$NAME.$SLURM_JOB_ID.yaml
REF=$GEODIVE_DATA_ROOT/references/compare/rl_pointer_v4
UV="$HOME/.local/bin/uv run --locked --no-sync"

# Any stage that fails must fail the job. `set -e` alone is not enough inside a pipe to
# tee, and a trailing successful `echo` must never become the job's exit status - that is
# exactly how job 170413 reported COMPLETED 0:0 over a crashed gate.
run_stage() {  # run_stage <label> <command...>
  local label="$1"; shift
  echo "=== $label $(date)" | tee -a "$LOG"
  set +e
  "$@" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "STAGE_FAILED $label rc=$rc $(date)" | tee -a "$LOG"
    exit "$rc"
  fi
}

echo "=== preflight $(date)" | tee -a "$LOG"
echo "deploy commit: $(cat DEPLOY_COMMIT 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo unset)" | tee -a "$LOG"
nvidia-smi -L 2>&1 | tee -a "$LOG"
for f in "$REF/ninecell_summary.json" "$REF/cell_s0_f0.json" "$REF/cell_s0_f0.records.npz" \
         slurm_logs/compare_gate.py slurm_logs/rl_onecell_check.py eval/configs/compare_rl.yaml; do
  [ -e "$f" ] || { echo "MISSING_INPUT $f" | tee -a "$LOG"; exit 2; }
done

# Build the one-cell config FROM the tracked nine-cell config, so it inherits whatever
# fixrl changed. Override only the cell set, the seed set and the output path.
echo "=== build one-cell config $(date)" | tee -a "$LOG"
$UV python - "$CFG" <<'PY' 2>&1 | tee -a "$LOG"
import sys, yaml
cfg = yaml.safe_load(open("eval/configs/compare_rl.yaml"))
cfg["parameters"]["cells"] = ["s0f0"]
cfg["parameters"]["seeds"] = [0]
cfg["output"] = "compare/rl_pointer.onecell_s0f0.json"
tie = cfg["parameters"].get("use_tie_targets", "<derived: key absent>")
print("use_tie_targets in the tracked config:", tie)
if tie is True:
    # Every reference cell measured tie prevalence 1.0e-5..4.7e-5 against a 1e-3 threshold
    # and recorded target_rule=canonical_smaller_node_index, i.e. FALSE. Running the A/B
    # with it still pinned true tests nothing.
    raise SystemExit("PREFLIGHT_FAILED use_tie_targets is still hard-coded true; "
                     "fixrl must restore the measured rule (or pin it false) first")
yaml.safe_dump(cfg, open(sys.argv[1], "w"), sort_keys=True)
print("wrote", sys.argv[1])
PY

run_stage dry-run $UV python eval/compare.py --config "$CFG" --device cuda --output "$OUT" --dry-run
run_stage compare $UV python eval/compare.py --config "$CFG" --device cuda --output "$OUT" --overwrite

echo "=== outputs $(date)" | tee -a "$LOG"
# Never filter this listing by the preset name: on the older tree a dotted preset lost its
# tail to Path.with_suffix and the records file was invisible to `grep "$NAME"`.
ls -la "$GEODIVE_RESULTS_ROOT/compare/" | grep -E "rl_pointer" | tee -a "$LOG"

# Read the records path from the summary's own field. Never reconstruct it.
RECORDS=$($UV python -c 'import json,sys; print(json.load(open(sys.argv[1]))["records"])' "$OUT")
echo "records from summary: $RECORDS" | tee -a "$LOG"
[ -s "$RECORDS" ] || { echo "MISSING_RECORDS $RECORDS" | tee -a "$LOG"; exit 5; }

# Decisive check first: head-fit bit-identity and the BC epoch/NLL snap-back.
run_stage head-and-bc-check $UV python slurm_logs/rl_onecell_check.py \
  --lean "$OUT" --ref "$REF" --cell s0f0 \
  --output "$GEODIVE_RESULTS_ROOT/compare/$NAME.headcheck.json"

# Cell + record gate, restricted to s0f0. --cells also skips the pooled nine-cell
# aggregate, which a one-cell run cannot match.
run_stage gate $UV python slurm_logs/compare_gate.py --mode rl_pointer --cells s0f0 \
  --lean "$OUT" --lean-records "$RECORDS" --ref "$REF" \
  --output "$GEODIVE_RESULTS_ROOT/compare/$NAME.gate.json"

echo "=== done $(date)" | tee -a "$LOG"

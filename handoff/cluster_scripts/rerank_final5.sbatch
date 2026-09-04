#!/bin/bash
#SBATCH --job-name=geodive_rerank5
#SBATCH --account=bdbl-tgirails
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=14:00:00
#SBATCH --output=/projects/bdbk/hiqbal/geodive_lean_b8ef9c6/slurm_logs/rerank_final5.%j.out
# Marshal II, 2026-09-03. PREPARED, NOT SUBMITTED. Successor to rerank_final4.sbatch (job 171323,
# TIMEOUT at 08:00:01 having printed only the two opening stage lines).
# Three coordinator-mandated changes over v4:
#   1. --time 08:00:00 -> 14:00:00.
#   2. PYTHONUNBUFFERED=1, so a long stage shows progress instead of sitting in a stdio buffer.
#      171323's log held two lines after eight hours; that is consistent with buffering hiding
#      output, and unbuffering is what makes "slow" distinguishable from "silent".
#   3. Runs from a FRESH deploy of merged lean b8ef9c6, not geodive_lean_final_src (ac39896),
#      whose eval/configs YAML the current validator would reject.
# Retains v4's hardening: set -euo pipefail and run_stage() checking ${PIPESTATUS[0]}.
set -euo pipefail
module load python/3.11.14 cuda/12.8.1
export UV_CACHE_DIR=/projects/bdbk/hiqbal/.uv_cache
export PYTHONUNBUFFERED=1
export GEODIVE_DATA_ROOT=/projects/bdbk/hiqbal/geodive_data
export GEODIVE_CKPT_ROOT=/projects/bdbk/hiqbal/geodive_ckpt
export GEODIVE_RESULTS_ROOT=/projects/bdbk/hiqbal/geodive_results
DEPLOY=/projects/bdbk/hiqbal/geodive_lean_b8ef9c6
cd "$DEPLOY"
UV="$HOME/.local/bin/uv run --locked --no-sync python"
LOG=slurm_logs/rerank_final5.${SLURM_JOB_ID:-manual}.stage.log
R=$GEODIVE_RESULTS_ROOT
T0=$(date +%s)
run_stage() {  # run_stage <label> <command...>
  local label="$1"; shift
  local t=$(date +%s)
  echo "=== $label START $(date) (+$(( (t - T0) / 60 ))m into job)" | tee -a "$LOG"
  set +e
  "$@" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  local e=$(( $(date +%s) - t ))
  if [ "$rc" -ne 0 ]; then
    echo "STAGE_FAILED $label rc=$rc after $(( e / 60 ))m $(date)" | tee -a "$LOG"
    exit "$rc"
  fi
  echo "=== $label OK in $(( e / 60 ))m$(( e % 60 ))s" | tee -a "$LOG"
}
COMMIT=$(cat DEPLOY_COMMIT 2>/dev/null || echo unset)
echo "=== rerank_final5 on $(pwd) commit $COMMIT $(date)" | tee -a "$LOG"
case "$COMMIT" in
  b8ef9c6*) ;;
  *) echo "WRONG_DEPLOY_COMMIT got '$COMMIT', expected b8ef9c6*" | tee -a "$LOG"; exit 2 ;;
esac
nvidia-smi -L 2>&1 | tee -a "$LOG"
# Preflight: fail before the GPU is spent, not after. The three slurm_logs/ sidecars are NOT in
# the repo; the deploy step must copy them in, so check them explicitly.
for f in eval/rerank.py eval/configs/rerank_canonical.yaml \
         slurm_logs/rerank_gate_final.py slurm_logs/make_b1_config.py slurm_logs/p8c1_compare.py \
         "$GEODIVE_DATA_ROOT/references/rerank"; do
  [ -e "$f" ] || { echo "MISSING_INPUT $f" | tee -a "$LOG"; exit 2; }
done
run_stage "rerank canonical (batched, visited_batch 32)" \
  $UV eval/rerank.py --config eval/configs/rerank_canonical.yaml --output rerank/paper_v5.json --overwrite --device cuda
run_stage "reference gate" \
  $UV slurm_logs/rerank_gate_final.py --summary "$R/rerank/paper_v5.json" --refs "$GEODIVE_DATA_ROOT/references/rerank" --output "$R/rerank/paper_v5.gate_references.json"
run_stage "P8c-1 build visited_batch=1 slice config" \
  $UV slurm_logs/make_b1_config.py --src eval/configs/rerank_canonical.yaml --dst slurm_logs/rerank_b1.yaml --output rerank/paper_b1_slice.json
run_stage "P8c-1 slice run (visited_batch 1)" \
  $UV eval/rerank.py --config slurm_logs/rerank_b1.yaml --overwrite --device cuda
run_stage "P8c-1 cross-shape comparison" \
  $UV slurm_logs/p8c1_compare.py --batched "$R/rerank/paper_v5.records.npz" --single "$R/rerank/paper_b1_slice.records.npz" --output "$R/rerank/paper_v5.p8c1.json"
echo "=== done $(date) total $(( ($(date +%s) - T0) / 60 ))m" | tee -a "$LOG"

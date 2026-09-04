#!/bin/bash
#SBATCH --job-name=geodive_rerank4
#SBATCH --account=bdbl-tgirails
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=/projects/bdbk/hiqbal/geodive_lean_final_src/slurm_logs/rerank_final4.%j.out
# Marshal II, 2026-09-03. HARDENED replacement for rerank_final.sbatch (jobs 171234/171313 both reported
# COMPLETED exit 0:0 while every stage crashed, because a bare `cmd | tee` returns tee's status).
# Rules now enforced here and in every launcher I own:
#   set -euo pipefail; each stage runs through run_stage(), which tees AND checks ${PIPESTATUS[0]},
#   printing STAGE_FAILED <label> rc=<n> and exiting with that code so sacct reports FAILED.
# Requires the deploy to carry ac39896 (optional patch sidecar). Verified before launch, not assumed.
set -euo pipefail
module load python/3.11.14 cuda/12.8.1
export UV_CACHE_DIR=/projects/bdbk/hiqbal/.uv_cache
export GEODIVE_DATA_ROOT=/projects/bdbk/hiqbal/geodive_data
export GEODIVE_CKPT_ROOT=/projects/bdbk/hiqbal/geodive_ckpt
export GEODIVE_RESULTS_ROOT=/projects/bdbk/hiqbal/geodive_results
cd /projects/bdbk/hiqbal/geodive_lean_final_src
UV="$HOME/.local/bin/uv run --locked --no-sync python"
LOG=slurm_logs/rerank_final4.${SLURM_JOB_ID:-manual}.stage.log
R=$GEODIVE_RESULTS_ROOT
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
echo "=== rerank_final4 on $(pwd) commit $(cat DEPLOY_COMMIT 2>/dev/null || echo unset) $(date)" | tee -a "$LOG"
nvidia-smi -L 2>&1 | tee -a "$LOG"
# Preflight: fail before the GPU is spent, not after.
for f in eval/rerank.py eval/configs/rerank_canonical.yaml \
         slurm_logs/rerank_gate_final.py slurm_logs/make_b1_config.py slurm_logs/p8c1_compare.py \
         "$GEODIVE_DATA_ROOT/references/rerank"; do
  [ -e "$f" ] || { echo "MISSING_INPUT $f" | tee -a "$LOG"; exit 2; }
done
run_stage "rerank canonical (batched, visited_batch 32)" \
  $UV eval/rerank.py --config eval/configs/rerank_canonical.yaml --output rerank/paper_v4.json --overwrite --device cuda
run_stage "reference gate" \
  $UV slurm_logs/rerank_gate_final.py --summary "$R/rerank/paper_v4.json" --refs "$GEODIVE_DATA_ROOT/references/rerank" --output "$R/rerank/paper_v4.gate_references.json"
run_stage "P8c-1 build visited_batch=1 slice config" \
  $UV slurm_logs/make_b1_config.py --src eval/configs/rerank_canonical.yaml --dst slurm_logs/rerank_b1.yaml --output rerank/paper_b1_slice.json
run_stage "P8c-1 slice run (visited_batch 1)" \
  $UV eval/rerank.py --config slurm_logs/rerank_b1.yaml --overwrite --device cuda
run_stage "P8c-1 cross-shape comparison" \
  $UV slurm_logs/p8c1_compare.py --batched "$R/rerank/paper_v4.records.npz" --single "$R/rerank/paper_b1_slice.records.npz" --output "$R/rerank/paper_v4.p8c1.json"
echo "=== done $(date)" | tee -a "$LOG"

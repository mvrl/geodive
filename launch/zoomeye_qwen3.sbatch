#!/bin/bash
#SBATCH --job-name=geodive-zoomeye-qwen3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
model=Qwen/Qwen3-VL-8B-Instruct
revision=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
mkdir -p "${GEODIVE_RESULTS_ROOT:?}/zoomeye"
(
  cd envs/zoomeye
  export VLLM_USE_FLASHINFER_SAMPLER=0
  exec uv run --locked --no-sync python -m vllm.entrypoints.cli.main serve "$model" \
    --revision "$revision" --served-model-name "$model" --trust-remote-code \
    --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 16384 \
    --max-num-seqs 32 --enforce-eager --limit-mm-per-prompt.image 2 \
    --mm-processor-kwargs '{"min_pixels":3136,"max_pixels":12845056}' \
    --generation-config vllm --enable-request-id-headers --port 8000
) >"${GEODIVE_RESULTS_ROOT}/zoomeye/qwen3_server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
for _ in {1..180}; do
  curl -fsS http://127.0.0.1:8000/v1/models >/dev/null && break
  kill -0 "$server_pid" 2>/dev/null || exit 1
  sleep 10
done
curl -fsS http://127.0.0.1:8000/v1/models >/dev/null
uv run --locked --no-sync geodive compare --config configs/compare.yaml \
  --preset zoomeye.qwen3_caption_first_tiles4

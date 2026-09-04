#!/bin/bash
#SBATCH --job-name=geodive-zoomeye
#SBATCH --output=logs/%x.out
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00

set -euo pipefail
cd "${GEODIVE_REPO:-$SLURM_SUBMIT_DIR}"
case "${ZOOMEYE_ENGINE:-}" in
  llava)
    model=llava-hf/llava-onevision-qwen2-7b-ov-hf
    revision=0d50680527681998e456c7b78950205bedd8a068
    config=run/configs/compare_zoomeye_llava.yaml
    max_sequences=48
    engine_args=()
    ;;
  qwen3)
    model=Qwen/Qwen3-VL-8B-Instruct
    revision=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
    config=run/configs/compare_zoomeye_qwen3.yaml
    max_sequences=32
    engine_args=(--enforce-eager --mm-processor-kwargs '{"min_pixels":3136,"max_pixels":12845056}')
    ;;
  *)
    echo "ZOOMEYE_ENGINE: expected llava or qwen3, got ${ZOOMEYE_ENGINE:-empty}" >&2
    exit 2
    ;;
esac
[[ -f zoomeye_runtime/uv.lock ]] || {
  echo "zoomeye_runtime/uv.lock: expected supplied Linux CUDA lock, got missing" >&2
  exit 2
}
[[ -x zoomeye_runtime/.venv/bin/python ]] || {
  echo "zoomeye_runtime/.venv/bin/python: expected supplied executable, got missing" >&2
  exit 2
}
mkdir -p "${GEODIVE_RESULTS_ROOT:?}/zoomeye"
(
  cd zoomeye_runtime
  export VLLM_USE_FLASHINFER_SAMPLER=0
  exec uv run --locked --no-sync python -m vllm.entrypoints.cli.main serve "$model" \
    --revision "$revision" --served-model-name "$model" --trust-remote-code \
    --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 16384 \
    --max-num-seqs "$max_sequences" --limit-mm-per-prompt.image 2 \
    --generation-config vllm --enable-request-id-headers --port 8000 "${engine_args[@]}"
) >"${GEODIVE_RESULTS_ROOT}/zoomeye/${ZOOMEYE_ENGINE}_server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
for _ in {1..180}; do
  curl -fsS http://127.0.0.1:8000/v1/models >/dev/null && break
  kill -0 "$server_pid" 2>/dev/null || exit 1
  sleep 10
done
curl -fsS http://127.0.0.1:8000/v1/models >/dev/null
uv run --locked --no-sync python run/compare.py --config "$config"

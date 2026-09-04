# ZoomEye runtime

This directory declares the Linux CUDA serving stack for the optional ZoomEye comparison. The platform-specific lock and environment are deployment inputs, not tracked artifacts: a Linux CUDA administrator must supply `uv.lock` generated from this `pyproject.toml` and a synchronized `.venv` before submission.

The launcher uses `uv run --locked --no-sync`, checks both inputs before uv starts, and reports `zoomeye_runtime/uv.lock: expected supplied Linux CUDA lock, got missing` or the corresponding Python executable error. This prevents uv from creating an empty nested environment on a clean deployment.

The supplied environment must provide CPython 3.11 and the exact Torch, Transformers, vLLM, and FlashInfer versions in `pyproject.toml`. The repository does not install or mutate this external runtime.

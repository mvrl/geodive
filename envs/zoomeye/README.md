# ZoomEye runtime

This isolated project pins the Linux CUDA serving stack used by both ZoomEye launchers. The repository's main environment remains the client and analysis environment.

Create the lock and environment on a Linux CUDA cluster node:

```bash
cd envs/zoomeye
uv lock
uv sync --locked
```

Do not generate `uv.lock` for this project on macOS because its exact Torch wheel is Linux CUDA-only. The launchers use `--locked --no-sync`, so create and sync the cluster-local lock before submission.

The launchers enter this directory and start vLLM through `python -m`. That puts `sitecustomize.py` on Python's startup path without setting `PYTHONPATH`.

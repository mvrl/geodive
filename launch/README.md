# Cluster launchers

Run these non-submitting checks from the repository root:

```bash
for script in launch/submit.sh launch/*.sbatch; do bash -n "$script"; done
launch/submit.sh --dry-run launch/setup.sbatch
SCRIPT=eval/descent.py CONFIG=eval/configs/descent_router.yaml \
  launch/submit.sh --dry-run launch/geodive.sbatch
ZOOMEYE_ENGINE=llava launch/submit.sh --dry-run launch/zoomeye.sbatch
```

`submit.sh --dry-run` validates the launcher and required environment values, then prints the `sbatch` invocation without submitting or creating logs. On a Slurm login node, remove `--dry-run` from the desired invocation to submit it.

| Launcher | Needs | Writes | Requested cost |
|---|---|---|---|
| `setup.sbatch` | Repository checkout, `uv.lock`, Python 3.11, and uv | Appends to `logs/geodive-setup.out` and prepares the root environment | Four CPUs, 16 GB, 30 minutes |
| `geodive.sbatch` | Root environment plus valid `SCRIPT` and `CONFIG` | Appends to `logs/geodive.out`; stage artifacts follow the config | Eight CPUs, 64 GB, one GPU, 12 hours |
| `zoomeye.sbatch` | Root environment, external ZoomEye runtime, model access, cache, imagery, and manifest | Appends launcher and server logs; writes engine-specific comparison artifacts | Eight CPUs, 96 GB, one GPU, 24 hours |

Set `GEODIVE_REPO` when submission does not start in the checkout. The single ZoomEye launcher accepts `ZOOMEYE_ENGINE=llava` or `ZOOMEYE_ENGINE=qwen3` and selects the pinned config and server flags.

The ZoomEye runtime is intentionally supplied outside this cross-platform repository. Before submission, a Linux CUDA administrator must place a compatible `envs/zoomeye/uv.lock` and synchronized `envs/zoomeye/.venv` in the checkout. The launcher checks both before invoking uv, so a missing runtime cannot create an empty environment or start a partial deployment. See [envs/zoomeye/README.md](../envs/zoomeye/README.md).

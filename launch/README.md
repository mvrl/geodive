# Cluster launchers

Run these non-submitting checks from the repository root:

```bash
for script in launch/submit.sh launch/*.sbatch; do bash -n "$script"; done
launch/submit.sh --dry-run launch/setup.sbatch
SCRIPT=run/descent.py CONFIG=run/configs/descent_router.yaml \
  launch/submit.sh --dry-run launch/geodive.sbatch
ZOOMEYE_ENGINE=llava launch/submit.sh --dry-run launch/zoomeye.sbatch
```

`submit.sh --dry-run` validates the launcher and required values, then prints the `sbatch` command without submitting or creating logs. Remove `--dry-run` only when ready to submit.

| Launcher | Needs | Writes | Requested cost |
|---|---|---|---|
| `setup.sbatch` | Checkout, `uv.lock`, Python 3.11, and uv | Appends to `logs/geodive-setup.out` and synchronizes the root environment | Four CPUs, 16 GB, 30 minutes |
| `geodive.sbatch` | Root environment plus `SCRIPT` and `CONFIG` | Appends to `logs/geodive.out`; stage artifacts follow the config | Eight CPUs, 64 GB, one GPU, 12 hours |
| `zoomeye.sbatch` | Root environment, external ZoomEye runtime, model access, cache, imagery, and manifest | Appends launcher and server logs; writes comparison artifacts | Eight CPUs, 96 GB, one GPU, 24 hours |

The GPU launchers contain no account or partition. Set your site's values before submission:

```bash
export SBATCH_ACCOUNT=your-account
export SBATCH_PARTITION=your-gpu-partition
```

The jobs rely on Slurm's normal export of the submitting shell environment, including the three GeoDIVE roots. Check account, partition, and GPU placement with your site's Slurm tools before a real submission.

Set `GEODIVE_REPO` if submission does not start in the checkout. `ZOOMEYE_ENGINE` accepts `llava` or `qwen3`. `VLLM_API_KEY` supplies an optional bearer token; unset defaults to `EMPTY` for the local launcher.

The ZoomEye CUDA serving environment is managed separately. A Linux administrator must provide `zoomeye_runtime/uv.lock` and a synchronized `zoomeye_runtime/.venv`; the launcher checks both before uv runs. See [zoomeye_runtime/README.md](../zoomeye_runtime/README.md).

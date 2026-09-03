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

Neither GPU launcher names a partition or an account, because those are site
values and this repository holds no machine-specific ones. Slurm reads them from
its own environment variables, so set them for your site before submitting:

```bash
export SBATCH_ACCOUNT=your-account
export SBATCH_PARTITION=your-gpu-partition
```

Without them the job takes your cluster's default partition, which is often a CPU
one. That is the failure to watch for: `geodive.sbatch` and `zoomeye.sbatch` each
request a GPU, and a site whose default partition has none will queue or fail the
job rather than reject the submission. Check the placement before submitting for
real, which costs nothing and consumes no allocation:

```bash
SCRIPT=eval/descent.py CONFIG=eval/configs/descent_router.yaml \
  sbatch --test-only launch/geodive.sbatch
```

It prints the partition and nodes the job would use.

Set `GEODIVE_REPO` when submission does not start in the checkout. The single ZoomEye launcher accepts `ZOOMEYE_ENGINE=llava` or `ZOOMEYE_ENGINE=qwen3` and selects the pinned config and server flags.

`VLLM_API_KEY` supplies the optional bearer token for an authenticated OpenAI-compatible endpoint; unset defaults to `EMPTY`, which is what the local launcher needs.

The ZoomEye runtime is intentionally supplied outside this cross-platform repository. Before submission, a Linux CUDA administrator must place a compatible `envs/zoomeye/uv.lock` and synchronized `envs/zoomeye/.venv` in the checkout. The launcher checks both before invoking uv, so a missing runtime cannot create an empty environment or start a partial deployment. See [envs/zoomeye/README.md](../envs/zoomeye/README.md).

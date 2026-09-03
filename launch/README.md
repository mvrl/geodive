# Cluster launchers

Launchers are short Slurm templates. Submit through `submit.sh` so the log directory exists before `sbatch` opens its output file.

| File | Purpose |
|---|---|
| `submit.sh` | Create the log directory and submit a launcher. |
| `setup.sbatch` | Synchronize the locked project environment. |
| `geodive.sbatch` | Run any plain script selected by `SCRIPT` and `CONFIG`. |
| `zoomeye_llava.sbatch` | Start the pinned LLaVA server and run its comparison config. |
| `zoomeye_qwen3.sbatch` | Start the pinned Qwen3 server and run its comparison config. |

```bash
SCRIPT=eval/descent.py CONFIG=eval/configs/descent_router.yaml \
  launch/submit.sh launch/geodive.sbatch
```

The ZoomEye launchers use the isolated project under `envs/zoomeye/`.

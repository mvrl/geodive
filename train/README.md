# Training

Run these commands from the repository root after setting the three deployment roots in the root guide:

```bash
uv run --locked python train/train.py --config train/config_smoke.yaml --device cpu --dry-run
uv run --locked python train/export.py --config train/export.yaml --dry-run
```

Both commands are safe configuration checks. Remove `--dry-run` only after supplying the inputs below.

| Config | Needs | Writes | Rough cost |
|---|---|---|---|
| `config_smoke.yaml` | Synthetic data only | `$GEODIVE_RESULTS_ROOT/train/image-smoke/released.ckpt` and `resolved.json` | Minutes on CPU |
| `config_bound_smoke.yaml` | Nothing; it is the guard fixture for the bound loss | No artifacts. Exits with `loss.bound.enabled: expected false until descendant tiles are available, got true` | Configuration check only |
| `config.yaml` | Git-10M imagery, instances, location index, and split from the root guide | `$GEODIVE_RESULTS_ROOT/train/image-paper/released.ckpt` plus Lightning checkpoints | GPU-hours |
| `config_heldout_overlap.yaml` | The same inputs plus its held-out Dense20K footprint split | `$GEODIVE_RESULTS_ROOT/train/image-heldout-overlap/released.ckpt` | GPU-hours |
| `config_text.yaml` | Caption and tile parquet files, saved imagery, and the named OpenCLIP checkpoint | `$GEODIVE_RESULTS_ROOT/train/text/georsclip_git10m.pt` | GPU-hours |
| `export.yaml` | `$GEODIVE_CKPT_ROOT/training.ckpt`, a Lightning checkpoint from an external run | `$GEODIVE_RESULTS_ROOT/checkpoints/released.ckpt` | Seconds to minutes |

Image training already writes a slim `released.ckpt`; export is a separate conversion path and is not the next step after `train.py`. Change `input` and `output` in a copy of `export.yaml` when converting another Lightning checkpoint.

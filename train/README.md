# Training

Run these commands from the repository root after setting the three deployment roots described in the
root guide. Both are safe configuration checks; remove `--dry-run` only after supplying the inputs.

```bash
uv run python train/train.py --config train/config.yaml --dry-run
uv run python train/export.py --config train/export.yaml --dry-run
```

| Config | Needs | Writes | Rough cost |
|---|---|---|---|
| `config.yaml` | Git-10M imagery, instances, location index, and split | `$GEODIVE_RESULTS_ROOT/train/image-paper/released.ckpt` plus Lightning checkpoints | GPU-hours |
| `config_text.yaml` | Caption and tile parquet files, saved imagery, and the named OpenCLIP checkpoint | `$GEODIVE_RESULTS_ROOT/train/text/georsclip_git10m.pt` | GPU-hours |
| `export.yaml` | `$GEODIVE_CKPT_ROOT/training.ckpt`, a Lightning checkpoint from an external run | `$GEODIVE_RESULTS_ROOT/checkpoints/released.ckpt` | Seconds to minutes |

Training and export are separate paths. Image training already writes a slim `released.ckpt`, so
export is **not** the next step after `train.py`; use it to convert a Lightning checkpoint produced
elsewhere, changing `input` and `output` in a copy of `export.yaml`.

With `target_mode: parent`, `min_anchor_zoom` is the configurable lower anchor-zoom bound.

`RungModule.cont_head` is retained so that existing bundles keep loading; current fitting and scoring
neither train nor consume it.

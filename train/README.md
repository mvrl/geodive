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

Image training writes a slim `released.ckpt` for inference and Lightning checkpoints for training
resume. The export command converts a checkpoint containing `state_dict` and inference constructor
metadata in `hyper_parameters`; set `input`, `output`, and `source_key_mapping` in an export recipe
to match the checkpoint.

With `target_mode: parent`, `min_anchor_zoom` is the configurable lower anchor-zoom bound.

`RungModule` returns a location, a positive scale, and a containment logit. The `variance_fixedk`
fitting objective and traversal priority use the location and scale; `cont_head.weight` and
`cont_head.bias` store the containment-logit projection in the head bundle.

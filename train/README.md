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

`config_text.yaml` requires these supplied inputs.

| Input | Path and required contents |
|---|---|
| Caption parquet | `$GEODIVE_RESULTS_ROOT/captions/git10m_v8.parquet` with `caption`, `anchor_tile_id`, and `region_id`. |
| Tile parquet | `$GEODIVE_DATA_ROOT/git10m-instances/all_tiles.parquet` with `tile_id` and `hf_indices`; each index list contains at most one imagery row. |
| Saved imagery dataset | `$GEODIVE_DATA_ROOT/git10m_arrow_cache` with an `image` column; tile indices address its `train` split when present. |
| OpenCLIP checkpoint | `$GEODIVE_CKPT_ROOT/encoders/RS5M_ViT-L-14.pt` for `ViT-L-14`. |

Caption anchors must map to imagery rows through the tile parquet. The recipe holds out eight regions
and requires more than eight usable regions.

Image training writes a slim `released.ckpt` for inference and Lightning checkpoints under `training/`.
`--resume` continues image training from `<output>/training/last.ckpt`, which must exist. It restores
the Lightning training state and replaces `released.ckpt` and `resolved.json` after fitting.
`--resume` and `--overwrite` are mutually exclusive; text training does not accept `--resume`.
A dry-run prints `existing_output: resume` without checking the checkpoint.

```bash
uv run python train/train.py --config train/config.yaml --resume
```

`--device` accepts `cpu`, `cuda`, or `cuda:<index>`. The export command converts a checkpoint containing `state_dict` and inference constructor
metadata in `hyper_parameters`; set `input`, `output`, and `source_key_mapping` in an export recipe
to match the checkpoint.

With `target_mode: parent`, `min_anchor_zoom` is the configurable lower anchor-zoom bound.

`RungModule` returns a location, a positive scale, and a containment logit. The `variance_fixedk`
fitting objective and traversal priority use the location and scale; `cont_head.weight` and
`cont_head.bias` store the containment-logit projection in the head bundle.

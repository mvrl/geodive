# GeoDIVE

GeoDIVE performs hierarchical satellite-image retrieval with learned subtree bounds, budgeted descent, and matched reranking.

## Scope

This repository reproduces the published results end to end from imagery and instance metadata: adapter training, cache building, bound fitting, budgeted descent, reranking, the comparison arms, and every table and figure.

It does not run multimodal-model inference. The ZoomEye comparison consumes stored model outputs as an input rather than regenerating them, so there is no inference path to look for.

## Setup

GeoDIVE requires Python 3.11 and [uv](https://docs.astral.sh/uv/) 0.11 or newer:

```bash
uv sync --locked --all-extras            # to run the pipeline
uv sync --locked --all-extras --group dev  # to run the tests as well
```

Extras carry the encoders, figure, and index dependencies, so a run started from the base install fails on an import rather than on your data.

Set the deployment roots before running a script:

```bash
export GEODIVE_DATA_ROOT=/path/to/data
export GEODIVE_CKPT_ROOT=/path/to/checkpoints
export GEODIVE_RESULTS_ROOT=/path/to/results
```

`GEODIVE_DATA_ROOT` is required. The checkpoint and results roots default to `checkpoints/` and `results/` beneath it. Copy `envs/geodive.env.example` when a shell environment file is useful.

## Quick check

```bash
uv run --locked python eval/descent.py --config eval/configs/descent_router.yaml --dry-run
```

Every script accepts `--config`, `--output`, `--overwrite`, and `--dry-run`, and some accept `--device` and `--seed`. `--dry-run` proves that the configuration, its paths, and the deployment roots resolve, and it touches no data, so it is the first command to run on a new machine.

## Data layout

Paths are relative to the deployment roots. Directory names in bold are fixed by the code; everything else is a name you choose in a config.

| Path | Root | Must contain |
|---|---|---|
| **`git10m/imagery`** | data | A Hugging Face dataset saved with `save_to_disk`, one row per tile, with an `image` column. A `train` split is used when present. |
| **`git10m/instances/inst_metadata.npz`** | data | Training instance arrays: one row per object with its source tile, pixel box, and zoom. |
| **`git10m/location_to_indices.pkl`** | data | A pickled mapping from tile id to exactly one imagery row. More than one row per tile is rejected. |
| **`git10m/spatial_split.json`** | data | The held-out split; the config names the key to read, `train_caption_ids` in the released recipe. |
| **`dense20k/imagery`** | data | The evaluation gallery as a Hugging Face dataset with `location` (tile id), `site_id`, and `image` columns. Tiles sharing a `site_id` form one search tree. |
| **`dense20k/instances/inst_metadata.npz`** | data | Evaluation instances: target tile id, pixel box, size fraction, and category, from which queries are sampled. |
| **`dense20k/instances/tag_vocab.pt`** | data | Optional category vocabulary; absent means categories stay uncategorized. |
| `released/cropmid_final.sanitized.ckpt` | checkpoint | The trained adapter. Any path under the checkpoint root works; the config names it. |
| `caches/image.{npz,json}` | results | Written by `eval/cache.py`. The `.npz` holds `node_emb`, `query_emb`, `gt`, `size_fracs`, and the anchor columns `anc_idx`, `gap`, `query_idx`, `target_score`, `dzoom`; the `.json` holds `node_ids`, `categories`, and optional `query_ids`. The stem is yours to name. |
| `caches/patches.{gallery,query}.npy` | results | Patch tokens for reranking, written by the patch cache mode. |
| `descent/`, `rerank/`, `compare/` | results | Stage outputs. Every filename comes from a config `output` key. |

Tile ids are `zoom_x_y` strings and the parent of `z_x_y` is `(z-1)_(x>>1)_(y>>1)`, the standard quadtree relation. The tree is built from those strings alone, so that naming is the one convention your data must match. The dataset directory names `git10m` and `dense20k` are fixed by the loaders. Config values may be written `data:`, `results:`, or `checkpoint:` followed by a relative path to resolve against the matching root.

## Run

Each YAML describes one experiment. These commands show the primary entry point in each folder:

```bash
uv run --locked python train/train.py --config train/config.yaml --device cpu
uv run --locked python eval/descent.py --config eval/configs/descent_router.yaml --device cpu
uv run --locked python paper/tables.py --config paper/configs/tables.yaml
```

The shipped configs request `cuda`; pass `--device cpu` or `--device mps` on a machine without one.

See [train/README.md](train/README.md), [eval/README.md](eval/README.md), [paper/README.md](paper/README.md), and [launch/README.md](launch/README.md) for the complete script tables.

## Test

```bash
uv run --locked pytest -q
```

That runs the tests shipped with this tree on CPU. Point `GEODIVE_REFERENCE_ROOT` at a directory of released caches and result artifacts to include any numerical parity tests that read them, and add `--slow` to include the long CPU replays, which are skipped by default.

## Cite

If this repository supports your work, cite *GeoDIVE: Geospatial Descent Informed by Value Estimation*.

GeoDIVE is licensed under Apache-2.0.

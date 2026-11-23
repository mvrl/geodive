# 🛰️ GeoDIVE

[![arXiv:2611.05697](https://img.shields.io/badge/arXiv-2611.05697-b31b1b.svg)](https://arxiv.org/html/2611.05697)

**Budget-aware hierarchical retrieval for satellite imagery.**

**Accepted to WACV 2027.**

GeoDIVE organizes satellite-image tiles into a quadtree and searches it under an explicit encoding
budget. Learned subtree bounds guide image-crop or text queries toward likely targets; optional
cosine or MaxSim late-interaction reranking refines the visited candidates.

The repository provides research code for preparing caches, fitting search heads, running retrieval
and comparisons, and evaluating results. Its stage drivers operate on prepared data and caches: they
do not download datasets or serve models.

**Start here:** [Setup](#setup) · [Run the image pipeline](#run-the-image-pipeline) ·
[Reading the outputs](#reading-the-outputs) · [Cite the paper](#cite)

## Contents

- [Setup](#setup)
- [Quick check](#quick-check)
- [What you need that is not in this repository](#what-you-need-that-is-not-in-this-repository)
- [Data layout](#data-layout)
- [Run the image pipeline](#run-the-image-pipeline)
- [Optional operations](#optional-operations)
- [Reading the outputs](#reading-the-outputs)
- [Repository layout](#repository-layout)
- [Glossary](#glossary)
- [Test](#test)
- [Cite](#cite)

## Setup

GeoDIVE requires Python 3.11 and [uv](https://docs.astral.sh/uv/) 0.11 or newer. Install the complete
locked environment once from the repository root:

```bash
uv sync --locked
```

That single command installs everything, including the encoders, the text lane, and the ZoomEye
client. Afterwards run scripts with `uv run python ...`.

Set the deployment roots before running a stage:

```bash
export GEODIVE_DATA_ROOT="$PWD/data"
export GEODIVE_CKPT_ROOT="$PWD/checkpoints"
export GEODIVE_RESULTS_ROOT="$PWD/results"
```

`GEODIVE_DATA_ROOT` is required. The checkpoint and results roots otherwise default to `checkpoints/`
and `results/` below it. Copy [.env.example](.env.example) when a shell environment file is useful.
In a recipe, values prefixed with `data:`, `results:`, or `checkpoint:` resolve below the matching
root.

## Quick check

```bash
uv run python run/descent.py --config run/configs/descent_router.yaml --dry-run
```

Run commands from the repository root. A dry-run parses the YAML, applies command-line overrides,
resolves the deployment roots, and prints the merged recipe with the ZoomEye `api_key` redacted.
It does **not** check paths, open data, load a checkpoint, or prove that the stage can execute.

`existing_output: fail` means the command would refuse to replace an existing output unless
`--overwrite` is passed. It does not mean the dry-run failed or that the path already exists.
Descent, rerank, comparison, and text-cache stages check for occupied outputs before computing.

Every pipeline entry point accepts `--config`, `--output`, `--overwrite`, and `--dry-run`.
Compute stages accept `--device`; `run/cache.py` and `train/train.py` also accept `--seed`.

## What you need that is not in this repository

- **Released adapter checkpoint.** Image cache recipes expect
  `$GEODIVE_CKPT_ROOT/released/cropmid_final.sanitized.ckpt` (1,212,697,188 bytes, sha256
  `767a96ad0f6ea817d0ba6e08f73812c143cb35d01a33dcef39aeaa9f053f45f6`). It is not hosted publicly yet;
  request it from the authors and check the hash.
- **Evaluation data.** A tile gallery and instance metadata in the layout below. Nothing in this
  repository downloads it.
- **DINOv3 satellite backbone.** Image and patch caching resolve the model configuration through
  Hugging Face before loading the released checkpoint's weights. Training additionally needs the
  pretrained weights for `facebook/dinov3-vitl16-pretrain-sat493m` through `dinov3_sat_vitl16`.
  Request model access and authenticate first. Populate the cache selected by `HF_HOME` before
  offline jobs. The loader sets `trust_remote_code=True`.
- **Text-lane inputs.** Supply captions and encoder weights where the mapping names a checkpoint
  file. The `cache_image_*.yaml` recipes produce the matching galleries for
  [text queries](run/README.md#text-queries). Supply the parquet and imagery inputs for
  [text training](train/README.md).
- **A vLLM server**, for the ZoomEye comparison only, provisioned separately.

No download URL is claimed until the released files are hosted.

## Data layout

| Path | Required format |
|---|---|
| `<dataset>/imagery` | A saved Hugging Face dataset with unique `location`, `site_id`, and `image` columns. Images are 256 px square. |
| `<dataset>/instances/inst_metadata.npz` | Aligned arrays `pixel_area_at_anchor`, `anchor_zoom`, `anchor_x`, `anchor_y`, and `bbox_px`; boxes have shape `[N,4]` in `xmin,ymin,xmax,ymax` order. Optional `tag_ids` and `tag_ids_ptr` form CSR-style category tags. |
| `<dataset>/instances/tag_vocab.pt` | Optional mapping from `(key, value)` pairs to tag indices used for category reporting. |
| `git10m/location_to_indices.pkl` | A tile-id-to-row mapping with exactly one imagery row per tile, optionally wrapped as `{"format": "git10m_location_to_indices_v1", "location_to_indices": ...}`. |
| `git10m/spatial_split.json` | A mapping whose configured split key names non-empty instance-row ids in `[0,N)`. |
| `caches/` | Image, text, and patch caches, written below the results root. |
| `heads/`, `descent/`, `rerank/`, `compare/` | Later stage outputs below the results root. |

`<dataset>` is the cache recipe's `dataset` value. Tile ids must use `zoom_x_y`, and the parent of
`z_x_y` is `(z-1)_(x>>1)_(y>>1)`. **Supply the parent tiles at every required level**: the cache
builder links existing rows and does not build a pyramid from a flat gallery.

The imagery `site_id` groups gallery tiles and stratifies the ZoomEye query sample; all tiles from a
selected gallery unit enter together. Cross-validation blocks by quadtree root, not by `site_id`.

`min_pixel_area` filters query objects by area, while `crop.min_pixels` and `data.min_pixels` set the
minimum padding on each side and are recorded as `min_pad_px`.

For category reporting, `tag_vocab: null` disables categories and records
`categories_source: disabled`. A non-null `tag_vocab` is a dataset-relative path that must exist, the
instance NPZ must contain `tag_ids` and `tag_ids_ptr`, and at least one query must carry a supported
category.

The optional Git-10M metadata check reads only `git10m/instances/inst_metadata.npz` below the data
root. It checks required arrays, row alignment, and `[N,4]` boxes, plus the declared dataset ids and
revision formats. It writes `$GEODIVE_RESULTS_ROOT/manifests/data.json` with those declarations and
the file's path, size, and hash. It does not check imagery, the location index, captions, or Dense20K
inputs. Evaluation-only and custom datasets go straight to the image pipeline.

```bash
uv run python run/cache.py --config run/configs/data_validate.yaml
```

## Run the image pipeline

These five commands form one connected chain. Each stage writes a summary JSON plus siblings that the
next stage reads; run them in order from the repository root.

```bash
uv run python run/cache.py    --config run/configs/cache_image.yaml
uv run python run/cache.py    --config run/configs/cache_patches.yaml
uv run python run/descent.py  --config run/configs/descent_router.yaml
uv run python run/descent.py  --config run/configs/descent_router_visited.yaml
uv run python run/rerank.py   --config run/configs/rerank_visited.yaml
```

| Stage | Reads | Writes | Rough cost |
|---|---|---|---|
| `cache_image.yaml` | Imagery, instances, adapter checkpoint | `caches/image.npz` and its JSON | GPU-hours |
| `cache_patches.yaml` | The image cache, imagery, instances, and adapter checkpoint | `caches/image.patches.*` | GPU-hours |
| `descent_router.yaml` | The image cache | `descent/router_all_arms.json`, scalar records, and `descent/router_all_arms.heads.pt` | Minutes to hours |
| `descent_router_visited.yaml` | The image cache and the heads above | `descent/router_all_arms_visited.records.npz` with per-query visited sets | Minutes to hours |
| `rerank_visited.yaml` | The image cache, visited records, and patch cache | `rerank/visited.json` and its record siblings | Depends on shortlist width |

Two points that are easy to get wrong:

- **Descent fits its own bound heads.** `descent_router.yaml` names no `head_bundle`, so it fits
  during the run and exports `descent/router_all_arms.heads.pt`. `descent_router_visited.yaml` then
  reuses that bundle instead of refitting. A bundle fitted on a different cache is rejected.
- **`fit_image.yaml` is a standalone head export, not a step in this chain.** Run it when you want a
  bound head as its own artifact; nothing above consumes its output.

Reranking needs per-query visited sets, so its producer must set `record_mode: visited_csr`.
`descent_router.yaml` records scalars only, which is why the separate visited recipe exists.
Visited MaxSim scores the cosine top-`shortlist` inside each visited set, with a width of 200 in
`rerank_visited.yaml` and `rerank_adaptive.yaml`. Scoring every visited candidate requires a width
at least as large as the largest visited set.

To start from another dataset, copy `cache_image.yaml`, `cache_patches.yaml`, `descent_router.yaml`,
`descent_router_visited.yaml`, and `rerank_visited.yaml`. Set `dataset` and `encoder` in both cache
recipes and `output` in all five. Repoint the patch recipe's `source_cache`, each downstream `cache`,
the visited descent's `head_bundle`, and the rerank recipe's `records` and `patch_cache` to the matching
outputs. `--dry-run` prints every resolved value, including typed defaults.

## Optional operations

| Task | Where |
|---|---|
| Train or export an adapter | [train/README.md](train/README.md) |
| Every stage recipe, with prerequisites and outputs | [run/README.md](run/README.md) |
| Text retrieval, adaptive search, exhaustive MaxSim, comparisons | [run/README.md](run/README.md) |
| Slurm launchers | [launch/README.md](launch/README.md) |
| ZoomEye serving project | [zoomeye_runtime/README.md](zoomeye_runtime/README.md) |

A comparison `preset` selects a registered parameter schema and dispatch key. Descent and rerank
`preset` values are free-form labels copied into output metadata; they do not select behaviour.

## Reading the outputs

Retrieval numbers are reported in **percentage points**, including MRR, which is additionally rounded
to three decimals. Misses count as zero.

- **Reach** is the fraction of queries whose target tile was visited within the budget; **R@k** is the
  fraction ranked within `k`. Reach bounds recall: a target that is never visited can never be ranked.
- **Requested** versus **realized** budget: a recipe requests an encode percentage, and the run records
  the percentage it actually spent. Adaptive runs select a cap per query, so compare realized caps.
- An **arm** is the recorded name of one retrieval or scoring variant. The NPZ `arm` column indexes the
  sibling `arms` catalog; a rerank recipe fails if a configured arm is absent from its source records.
- Confidence intervals come from a site-level bootstrap: `geodive/protocol.py` takes one value per
  record and resamples whole sites, and a paired comparison uses the same site draw for both arms.
- Dataset, fold, seed label, and cost basis are preserved across stage boundaries. Changing them
  invalidates comparison against earlier records rather than producing a comparable number.

## Repository layout

| Path | Contents |
|---|---|
| `geodive/` | The library. `descent/core.py` runs fixed-budget and adaptive descent, `descent/search.py` holds the frontier searches, `bounds/` defines and fits the subtree-bound heads, and `rerank/core.py` replays visited sets. |
| `run/` | Cache, fit, descent, rerank, and comparison entry points with their YAML recipes. |
| `train/` | Adapter training, checkpoint export, and their configs. |
| `launch/` | Site-neutral Slurm launchers and a validation wrapper. |
| `zoomeye_runtime/` | The separately managed ZoomEye serving project. |
| `tools/` | Maintenance utilities. |
| `.env.example` | Template for the deployment roots. |

The pipeline entry points are `train/train.py`, `train/export.py`, `run/cache.py`, `run/fit.py`,
`run/descent.py`, `run/rerank.py`, and `run/compare.py`.

## Glossary

An **arm** is one recorded retrieval or scoring variant. An **on-policy tree model (OTM)** refits from
its own traversal states; a **tree-deep model (TDM)** predicts whether a query target lies below a
node; **visual active search (VAS)** learns a search policy; **approximate nearest neighbour (ANN)**
search returns a non-exhaustive similarity shortlist; the **pointer** model selects the next frontier
node and is trained by behaviour cloning on oracle traversals, not by reinforcement learning; **Blom
calibration** estimates the expected maximum of Normal scores; and **MaxSim** is patch-token late
interaction. The token `ext` marks the extended text budget and rank grid.

See [geodive/descent/core.py](geodive/descent/core.py) and
[geodive/comparisons/__init__.py](geodive/comparisons/__init__.py) for the executable definitions.

## Test

```bash
uv run python -m pytest -q
```

## Cite

If you build on GeoDIVE, please cite the paper:

```bibtex
@inproceedings{iqbal2026geodivegeospatialdescentinformed,
      title={GeoDIVE: Geospatial Descent Informed by Value Estimation},
      author={Hamza Iqbal and Dan Cher and Eric Xing and Pranavi Kolouju and Abby Stylianou and Robert Pless and Nathan Jacobs},
      booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
      year={2027},
      eprint={2611.05697},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.05697},
}
```

For reproducibility, also record the repository revision and the dataset, split, checkpoint, and
configuration used.

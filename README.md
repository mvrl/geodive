# GeoDIVE

GeoDIVE performs hierarchical satellite-image retrieval with learned subtree bounds, budgeted descent, and matched reranking.

## Contents

- [Scope](#scope)
- [Where the method lives](#where-the-method-lives)
- [Setup](#setup)
- [Quick check](#quick-check)
- [Repository layout](#repository-layout)
- [What you need that is not in this repository](#what-you-need-that-is-not-in-this-repository)
- [Data layout](#data-layout)
- [Offline smoke chain](#offline-smoke-chain)
- [Workflow](#workflow)
- [Paper artifact map](#paper-artifact-map)
- [Verify](#verify)
- [Test](#test)
- [Cite](#cite)

## Scope

This repository contains the training, cache, search, comparison, and publication code for GeoDIVE. It also contains a tracked snapshot of the submitted paper artifacts. The image and text retrieval lanes are supported; text runs consume caption parquet files prepared outside this repository. ZoomEye comparisons call a separately provisioned vLLM server.

## Where the method lives

- `geodive/descent/core.py` runs fixed-budget and validation-selected adaptive descent.
- `geodive/descent/search.py` contains the exact-cap and whole-child-batch frontier searches.
- `geodive/bounds/` defines, fits, calibrates, and loads the subtree-bound heads.
- `geodive/rerank/core.py` replays visited sets and applies cosine or MaxSim reranking.

## Setup

GeoDIVE requires Python 3.11 and [uv](https://docs.astral.sh/uv/) 0.11 or newer. Install the complete locked environment from the repository root with one command:

```bash
uv sync --locked
```

All Python features, including encoders, text retrieval, figures, and the ZoomEye client, are installed by that command. Run scripts as `uv run --locked --no-sync ...` so a command never changes the environment.

Set deployment roots before running a script:

```bash
export GEODIVE_DATA_ROOT="$PWD/data"
export GEODIVE_CKPT_ROOT="$PWD/checkpoints"
export GEODIVE_RESULTS_ROOT="$PWD/results"
```

`GEODIVE_DATA_ROOT` is required. The checkpoint and results roots otherwise default to `checkpoints/` and `results/` below it. Copy [.env.example](.env.example) when a shell environment file is useful.

## Quick check

```bash
uv run --locked --no-sync python run/descent.py --config run/configs/descent_router.yaml --dry-run
```

Run commands from the repository root. A dry-run parses the YAML, applies command-line overrides, resolves deployment roots, and prints every merged default. It does not check paths, open data, load a checkpoint, or prove that the stage can execute.

Every pipeline Python entry point accepts `--config`, `--output`, `--overwrite`, and `--dry-run`; some also accept `--device` and `--seed`.

## Repository layout

| Path | Contents |
|---|---|
| `.env.example` | Template for the deployment roots. |
| `run/` | Cache, fit, descent, rerank, and comparison entry points plus their YAML recipes. |
| `geodive/` | Reusable library code; the method files are listed above. |
| `launch/` | Site-neutral Slurm launchers and validation wrapper. |
| `paper/` | Publication entry points, configs, assets, and the tracked submitted snapshot. |
| `tests/` | Development tests; shareable builds keep a small installed-package smoke test. |
| `tools/` | Shareable-tree builder and maintenance utilities. |
| `train/` | Image/text adapter training, checkpoint export, and their configs. |
| `zoomeye_runtime/` | Separately managed ZoomEye CUDA serving project. |

The eleven pipeline scripts are:

| Script | Purpose |
|---|---|
| `train/train.py` | Train an image or text adapter. |
| `train/export.py` | Convert a Lightning checkpoint to the slim release format. |
| `run/cache.py` | Validate instance metadata or build image, patch, text, and subset caches. |
| `run/fit.py` | Fit bound heads from a cache. |
| `run/descent.py` | Run fixed-budget or adaptive hierarchical search. |
| `run/rerank.py` | Rerank descent candidates with cosine or MaxSim. |
| `run/compare.py` | Run one registered comparison preset. |
| `paper/tables.py` | Aggregate source artifacts and render paper tables. |
| `paper/qualitative.py` | Export qualitative cases used by the figure stage. |
| `paper/figures.py` | Render or validate the paper figures. |
| `paper/verify.py` | Check a publication build against the tracked references. |

## What you need that is not in this repository

- **Released adapter checkpoint.** Image cache configs expect `$GEODIVE_CKPT_ROOT/released/cropmid_final.sanitized.ckpt` (1,212,697,188 bytes, sha256 `767a96ad0f6ea817d0ba6e08f73812c143cb35d01a33dcef39aeaa9f053f45f6`). It is not hosted publicly yet; request it from the authors and check the hash. The smoke recipes' `released.ckpt` is a different file that `train/config_smoke.yaml` builds locally in minutes.
- **Artifact/reference bundle.** Put the bundle at `$GEODIVE_DATA_ROOT`; `paper/configs/tables.yaml`, `paper/configs/figures.yaml`, and `paper/configs/qualitative.yaml` name the exact paths below its `results_pull/`, `results/`, `figures/`, and `references/` directories. Its size and sha256 will be listed here once it is hosted; until then request it from the authors.
- **DINOv3 satellite backbone.** Paper training uses `facebook/dinov3-vitl16-pretrain-sat493m` through `dinov3_sat_vitl16`. Obtain gated access and authenticate with Hugging Face before training; the loader sets `trust_remote_code=True`.
- **Poppler.** `paper/figures.py` requires the `pdftoppm` executable on `PATH`. This is the only system package required beyond Python and uv.

No download URL is claimed until the released files are hosted.

## Data layout

| Path | Required format |
|---|---|
| `git10m/imagery` | A Hugging Face dataset saved with `save_to_disk`, with an `image` column and optionally a `train` split. |
| `git10m/instances/inst_metadata.npz` | Aligned arrays `pixel_area_at_anchor`, `anchor_zoom`, `anchor_x`, `anchor_y`, and `bbox_px`; boxes have shape `[N,4]` in `xmin,ymin,xmax,ymax` order. |
| `git10m/location_to_indices.pkl` | A tile-id-to-row mapping with exactly one imagery row per tile, optionally wrapped as `{"format": "git10m_location_to_indices_v1", "location_to_indices": ...}`. |
| `git10m/spatial_split.json` | A mapping whose configured split key names non-empty instance-row ids in `[0,N)`. |
| `<dataset>/imagery` | A saved Hugging Face dataset with unique `location`, `site_id`, and `image` columns. Images are 256 px square. |
| `<dataset>/instances/inst_metadata.npz` | The five aligned arrays above. Optional `tag_ids` and `tag_ids_ptr` form CSR-style category tags. |
| `<dataset>/instances/tag_vocab.pt` | Optional mapping from `(key, value)` pairs to tag indices. Without it, every query category is `other`. |
| `caches/` | Image, text, and patch caches written below the results root. |
| `heads/`, `descent/`, `rerank/`, `compare/` | Later stage outputs below the results root. |

`<dataset>` is the cache recipe's `dataset` value. `site_id` groups tiles into complete gallery units; all tiles from a selected site enter together. Tile ids must use `zoom_x_y`, and the parent of `z_x_y` is `(z-1)_(x>>1)_(y>>1)`. Supply the parent tiles at every required level: the cache builder links existing rows and does not create a pyramid from a flat gallery.

The current non-smoke builder keeps objects of at least 300 px², samples at most 5,000 queries with seed 42, and uses the full gallery. The command-line `--seed` does not change that non-smoke sample. A training recipe with `target_mode: parent` accepts anchor zooms above 10. Values prefixed with `data:`, `results:`, or `checkpoint:` resolve below the matching deployment root.

To start with another dataset, copy `cache_image.yaml`, `fit_image.yaml`, `descent_router.yaml`, and `rerank_canonical.yaml`; change `dataset`, `encoder`, `output`, and `cache` as needed. Some values come from typed defaults, and `--dry-run` prints the complete resolved recipe. A comparison `preset` selects a parameter schema, not a dataset.

## Offline smoke chain

This CPU chain constructs its own tiny backbone, images, queries, and tree. It needs no network, external data, or released checkpoint. Validate all six stages first:

```bash
uv run --locked --no-sync python train/train.py --config train/config_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python run/cache.py --config run/configs/cache_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python run/cache.py --config run/configs/cache_patches_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python run/fit.py --config run/configs/fit_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python run/descent.py --config run/configs/descent_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python run/rerank.py --config run/configs/rerank_smoke.yaml --device cpu --dry-run
```

Remove `--dry-run` and run the same commands in order to execute train → cache → patches → fit → descent → rerank. The cache feeds fit and descent; rerank consumes the descent records and patch cache. All outputs stay below `$GEODIVE_RESULTS_ROOT`.

## Workflow

| Stage | Main input | Main output | Rough cost |
|---|---|---|---|
| Training | Git-10M data or synthetic smoke data | `train/.../released.ckpt` | Smoke: minutes on CPU; paper recipe: GPU-hours |
| Cache | Evaluation data and an adapter | `caches/*` | Full image or patch cache: GPU-hours |
| Fit | Bound cache | `heads/*` | Minutes to hours |
| Descent | Bound cache and optional heads | Summary and record siblings | Minutes to hours |
| Rerank | Descent records and optional patch cache | Summary and record siblings | Full visited MaxSim: about eight H100-hours |
| Compare | Preset-specific artifacts | One preset-specific result stem | Minutes to hours; ZoomEye can take up to 24 hours |
| Paper | External source bundle or tracked submitted snapshot | Tables, images, figures, and gate JSON | Seconds to minutes after inputs exist |

See [train/README.md](train/README.md), [run/README.md](run/README.md), [paper/README.md](paper/README.md), and [launch/README.md](launch/README.md) for commands, prerequisites, outputs, and limits.

## Paper artifact map

The tracked [manifest](paper/submitted/manifest.json) records these producers.

| Paper ids | Producer config | Output |
|---|---|---|
| M-T1 | `paper/configs/tables.yaml` | `inputs/m_t1_ablation.json`, `tables/tab_ablation_joint.tex` |
| M-T2 | `paper/configs/tables.yaml` | `inputs/m_t2_rerank.json`, `tables/tab_rerank.tex` |
| M-T3 | `paper/configs/tables.yaml` | `inputs/m_t3_size_strata.json`, `ledgers/m_t3.json` |
| S-T1 | `paper/configs/tables.yaml` | `inputs/s_t1_text_grid.json`, `ledgers/s_t1.json` |
| S-T2 | `paper/configs/tables.yaml` | `inputs/s_t2_text_encoders.json`, `tables/supp_tab_text_encoders.tex` |
| S-T3 | `paper/configs/tables.yaml` | `inputs/s_t3_image_encoders.json`, `tables/supp_tab_encoders.tex` |
| S-T4 | `paper/configs/tables.yaml` | `inputs/s_t4_strata.json`, `tables/supp_tab_strata.tex` |
| S-T5 | `paper/configs/tables.yaml` | `inputs/s_t5_main_full.json`, `tables/supp_tab_main_full.tex` |
| S-T6 | `paper/configs/tables.yaml` | `inputs/s_t6_blom.json`, `ledgers/s_t6.json` |
| S-T7 | `paper/configs/tables.yaml` | `inputs/s_t7_zoomeye.json`, `ledgers/s_t7.json` |
| S-T8 | `paper/configs/tables.yaml` | `inputs/s_t8_policies.json`, `ledgers/s_t8.json` |
| S-T9 | `paper/configs/tables.yaml` | `inputs/s_t9_mechanisms.json`, `ledgers/s_t9.json` |
| S-T10 | `paper/configs/tables.yaml` | `inputs/s_t10_synthetic_depth.json`, `ledgers/s_t10.json` |
| M-F1–M-F5 | `paper/configs/figures.yaml` | `reference_figures/m_f1.pdf` through `m_f5.pdf` |
| S-F1–S-F4 | `paper/configs/figures.yaml` | `reference_figures/s_f1.pdf` through `s_f4.pdf` |

M-F4 also consumes the cases produced by `paper/configs/qualitative.yaml`. Paths in the output column are below `$GEODIVE_RESULTS_ROOT/paper/artifacts/`.

## Verify

The verifier reads generated artifacts from `$GEODIVE_RESULTS_ROOT/paper/artifacts/`. A fresh clone has no `paper/artifacts/` until a build writes it or a seed creates it. When `GEODIVE_RESULTS_ROOT` is unset, it defaults to `$GEODIVE_DATA_ROOT/results`, not the checkout.

To verify the tracked snapshot, seed a separate results root from `paper/submitted/` and keep the data root empty so it does not represent a mounted external reference bundle:

```bash
paper_data="$(mktemp -d)"
paper_results="$(mktemp -d)"
mkdir -p "$paper_results/paper"
cp -R paper/submitted "$paper_results/paper/artifacts"
GEODIVE_DATA_ROOT="$paper_data" GEODIVE_RESULTS_ROOT="$paper_results" \
  uv run --locked --no-sync python paper/verify.py --config paper/configs/verify.yaml \
  --output "$paper_results/gate.json"
```

It compares artifact identities, table cells, tables, and figures inside the
seeded snapshot and records source-tree, configuration, and lock-file digests.
Contributor size limits are enforced by the development test suite. The gate
exits non-zero on any published-artifact mismatch.

## Test

```bash
uv run --locked --no-sync pytest -q
```

In a shareable tree this runs the installed-package smoke test.

<!-- dev-only:start -->
In the development tree it runs the default CPU suite. Two roots enable reference tests that skip when unset: `GEODIVE_REFERENCE_ROOT` for released numerical artifacts and `GEODIVE_TEXT_REFERENCE_ROOT` for text-lane cells. Add `--slow` for long CPU replays. Use `-rs` to list skip reasons.
<!-- dev-only:end -->

## Cite

If this repository supports your work, cite *GeoDIVE: Geospatial Descent Informed by Value Estimation*.

GeoDIVE is licensed under Apache-2.0.

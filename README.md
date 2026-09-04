# GeoDIVE

GeoDIVE performs hierarchical satellite-image retrieval with learned subtree bounds, budgeted descent, and matched reranking.

## Scope

This repository contains the training, cache, search, comparison, and publication code plus a tracked snapshot of the submitted paper artifacts. Rebuilding those paper artifacts also needs the external GeoDIVE paper source bundle described in [paper/README.md](paper/README.md); that bundle is not distributed in this tree. Multimodal caption generation is outside the supported command surface, while the optional ZoomEye comparison can call a separately provisioned vLLM server.

## Setup

GeoDIVE requires Python 3.11 and [uv](https://docs.astral.sh/uv/) 0.11 or newer. From the repository root, this locked command creates or updates the environment and proves the package imports:

```bash
uv run --locked --all-extras python -c "import geodive"
```

Set deployment roots before running a script:

```bash
export GEODIVE_DATA_ROOT="$PWD/data"
export GEODIVE_CKPT_ROOT="$PWD/checkpoints"
export GEODIVE_RESULTS_ROOT="$PWD/results"
```

`GEODIVE_DATA_ROOT` is required. The checkpoint and results roots otherwise default to `checkpoints/` and `results/` below it. Copy [envs/geodive.env.example](envs/geodive.env.example) when a shell environment file is useful.

## Quick check

```bash
uv run --locked python eval/descent.py --config eval/configs/descent_router.yaml --dry-run
```

Run commands from the repository root. A dry-run parses the YAML, applies command-line overrides, and prints root-qualified strings. It does not check that paths exist, open data, load a checkpoint, or prove that the stage can execute.

Every pipeline Python entry point accepts `--config`, `--output`, `--overwrite`, and `--dry-run`; some also accept `--device` and `--seed`.

## Data layout

| Path | Root | Must contain |
|---|---|---|
| `git10m/imagery` | data | A Hugging Face dataset saved with `save_to_disk`, with an `image` column and optionally a `train` split. |
| `git10m/instances/inst_metadata.npz` | data | Training object rows with source tile, pixel box, and zoom fields. |
| `git10m/location_to_indices.pkl` | data | A mapping from each tile id to exactly one imagery row. |
| `git10m/spatial_split.json` | data | The released held-out split. |
| `<dataset>/imagery` | data | Evaluation rows with `location`, `site_id`, and `image` columns. |
| `<dataset>/instances/inst_metadata.npz` | data | Evaluation targets, boxes, size fractions, and categories. |
| `<dataset>/instances/tag_vocab.pt` | data | Optional category vocabulary. |
| `released/cropmid_final.sanitized.ckpt` | checkpoint | The released adapter, or another checkpoint named by the selected config. |
| `caches/` | results | Image, text, and patch caches written by `eval/cache.py`. |
| `descent/`, `rerank/`, `compare/` | results | Stage outputs named by each config's `output`. |

`<dataset>` is the `dataset` key of the cache recipe, so evaluating your own tiles
means placing them in a sibling directory under the data root with the three entries
above and naming it there. The paper configs name `dense20k`. Each cache records the
dataset it was built from and refuses to resume against a different one. The training
paths above are likewise ordinary config keys, so training on other imagery needs no
code change. `smoke` is reserved for the synthetic evalset.

Tile ids must use `zoom_x_y`. The parent of `z_x_y` is `(z-1)_(x>>1)_(y>>1)`. Values prefixed with `data:`, `results:`, or `checkpoint:` resolve below the matching root.

## Workflow

The runnable order is data manifest, optional adapter training, image cache, optional patch cache, bound fit, descent, reranking or comparisons, paper tables, qualitative export, figures, and verification.

| Stage | Main input | Main output | Rough cost |
|---|---|---|---|
| Training | Git-10M data or synthetic smoke data | `train/.../released.ckpt` | Smoke: minutes on CPU; paper recipe: GPU-hours |
| Cache | Dense20K data and an adapter | `caches/*` | Full image or patch cache: GPU-hours |
| Fit | Bound cache | `heads/*` | Minutes to hours |
| Descent | Bound cache and optional heads | Summary and record siblings | Minutes to hours |
| Rerank | Descent records and optional patch cache | Summary and record siblings | Full visited MaxSim: about eight H100-hours |
| Compare | Preset-specific artifacts | One preset-specific result stem | Minutes to hours; ZoomEye can take up to 24 hours |
| Paper | External source bundle or tracked submitted snapshot | Tables, images, figures, and gate JSON | Seconds to minutes after inputs exist |

See [train/README.md](train/README.md), [eval/README.md](eval/README.md), [paper/README.md](paper/README.md), and [launch/README.md](launch/README.md) for commands, prerequisites, outputs, and limits.

## Verify

Check a build of this repository against the published numbers. The command is
self-contained; it needs no external data.

```bash
GEODIVE_DATA_ROOT="$(mktemp -d)" GEODIVE_RESULTS_ROOT="$PWD" uv run --locked python paper/verify.py --config paper/configs/verify.yaml --output "$(mktemp -d)/gate.json"
```

It compares artifact identities, table cells, tables, and figures against the
tracked snapshot and records source-tree, configuration, and lock-file digests.
Contributor size limits are enforced by the development test suite. The gate
exits non-zero on any published-artifact mismatch.

<!-- dev-only:start -->
## Test

```bash
uv run --locked pytest -q
```

This runs the default CPU suite. Two roots enable the reference tests, which
skip when unset: `GEODIVE_REFERENCE_ROOT` for released numerical artifacts and
`GEODIVE_TEXT_REFERENCE_ROOT` for the text-lane cells. Add `--slow` for long CPU
replays. Use `-rs` to list what skipped and why.
<!-- dev-only:end -->

## Cite

If this repository supports your work, cite *GeoDIVE: Geospatial Descent Informed by Value Estimation*.

GeoDIVE is licensed under Apache-2.0.

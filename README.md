# GeoDIVE

GeoDIVE performs hierarchical satellite-image retrieval with learned subtree bounds, budgeted descent, and matched reranking.

## Setup

GeoDIVE requires Python 3.11 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

Set the three deployment roots before running a script:

```bash
export GEODIVE_DATA_ROOT=/path/to/data
export GEODIVE_CKPT_ROOT=/path/to/checkpoints
export GEODIVE_RESULTS_ROOT=/path/to/results
```

`GEODIVE_DATA_ROOT` is required. The checkpoint and results roots default to `checkpoints/` and `results/` beneath it. Copy `envs/geodive.env.example` when a shell environment file is useful.

## Run

Each YAML describes one experiment. These commands show the primary entry point in each folder:

```bash
uv run --locked python train/train.py --config train/config.yaml
uv run --locked python eval/descent.py --config eval/configs/descent_router.yaml --device cpu
uv run --locked python paper/tables.py --config paper/configs/tables.yaml
```

See [train/README.md](train/README.md), [eval/README.md](eval/README.md), [paper/README.md](paper/README.md), and [launch/README.md](launch/README.md) for the complete script tables.

## Test

```bash
uv run --locked pytest -q
GEODIVE_REFERENCE_ROOT=/path/to/reference uv run --locked pytest -q
```

The optional reference root supplies the released caches and result artifacts used by numerical parity tests.

## Cite

If this repository supports your work, cite *GeoDIVE: Geospatial Descent Informed by Value Estimation*.

GeoDIVE is licensed under Apache-2.0.

# Pipeline

GeoDIVE has one ordered, configuration-driven path. Every stage reads a typed YAML file, records a stable run identity, and writes only its declared artifact boundary.

| Order | Stage | Current input boundary | Intended output boundary |
|---:|---|---|---|
| 1 | `data` | External dataset snapshots and instance metadata | Validated manifest and optional caption assets |
| 2 | `train` | Training instances or captions | Adapter checkpoint and provenance sidecar |
| 3 | `export-checkpoint` | Training checkpoint | Sanitized runtime checkpoint |
| 4 | `cache` | Released checkpoint and evaluation data | Image, text, subset, or patch cache |
| 5 | `fit` | Bound cache and site folds | Typed head bundle |
| 6 | `descent` | Cache and head bundle | Canonical per-query records |
| 7 | `rerank` | Visited records and patch cache | Matched plain and MaxSim records |
| 8 | `compare` | Shared caches, folds, records, or endpoint | Comparison records |
| 9 | `qualitative` | Records, imagery, and head bundle | Checksummed case assets |
| 10 | `report` | Canonical records and summaries | Compact artifact bundle and tables |
| 11 | `figures` | Artifact manifest and static sources | Submitted figure set |
| 12 | `verify` | Sources, configs, locks, artifacts, and references | Machine-readable gate report |

Every listed stage executes its declared artifact boundary. A dry run never opens a dataset, cache, checkpoint, or model.

Large arrays and runtime outputs live beneath the configured deployment roots. The repository contains code, compact configurations, documentation, tests, and a frozen publication snapshot.

## Text retrieval lane

The text lane uses the same cache, fold, fit, traversal, rerank, and reporting contracts as image retrieval:

```text
caption context -> caption shards -> merged caption corpus
                                      |
                                      +-> aligned tower training
                                      |
image gallery cache + captions + aligned checkpoint -> text cache -> 74-site subset
                                                               |
                                                               +-> fit -> descent -> rerank
                                                               |
                                                               +-> OTM or pointer comparison -> report
```

The fixed recipes live in `configs/data_text.yaml`, `configs/train_text.yaml`, `configs/cache_text.yaml`, `configs/descent_text.yaml`, `configs/rerank_text.yaml`, `configs/compare_text.yaml`, and `configs/report_text.yaml`. Use `--preset` to select a named block from a multi-preset file. Text reranking replays exact visited prefixes with cosine because text caches do not contain patch tokens. The caption example preset pins instance IDs 10822 and 9184, and every caption crop uses 0.30 proportional padding with a 16-pixel minimum.

Caption generation, raster context construction, aligned tower training, image-gallery cache construction, text-cache encoding, head fitting, descent, reranking, and comparison require the cluster datasets and checkpoints beneath `GEODIVE_DATA_ROOT`. Configuration dry runs, prompt and crop tests, synthetic cache/subset tests, result JSON loading, and pointer-record aggregation run on CPU without those large inputs. The optional caption runtime is installed by the `text` extra on Linux.

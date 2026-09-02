# Pipeline

GeoDIVE has one ordered, configuration-driven path. Every stage reads a typed YAML file, records a stable run identity, and writes only its declared artifact boundary.

| Order | Stage | Current input boundary | Intended output boundary |
|---:|---|---|---|
| 1 | `data` | External dataset snapshots and instance metadata | Validated manifest and optional caption assets |
| 2 | `train` | Training instances or captions | Adapter checkpoint and provenance sidecar |
| 3 | `export-checkpoint` | Training checkpoint | Sanitized released checkpoint |
| 4 | `cache` | Released checkpoint and evaluation data | Image, text, subset, or patch cache |
| 5 | `fit` | Bound cache and site folds | Typed head bundle |
| 6 | `descent` | Cache and head bundle | Canonical per-query records |
| 7 | `rerank` | Visited records and patch cache | Matched plain and MaxSim records |
| 8 | `compare` | Shared caches, folds, records, or endpoint | Comparison records |
| 9 | `qualitative` | Records, imagery, and head bundle | Checksummed case assets |
| 10 | `report` | Canonical records and summaries | Compact artifact bundle and tables |
| 11 | `figures` | Artifact manifest and static sources | Submitted figure set |
| 12 | `verify` | Sources, configs, locks, artifacts, and references | Machine-readable gate report |

The current package establishes configuration, I/O, records, cost, RNG, and protocol contracts. Stage execution beyond validation is introduced by later migration steps. A dry run never opens a dataset, cache, checkpoint, or model.

Large arrays and runtime outputs live beneath the configured deployment roots. The repository contains code, compact configurations, documentation, tests, and later the bounded publication artifact inputs.

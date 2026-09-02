# Configuration

Every YAML begins with the same header:

```yaml
schema_version: 1
stage: descent
run:
  id: descent-fixed
  seed: 0
  device: cuda
  workers: 0
paths:
  data_root: ${GEODIVE_DATA_ROOT}
  checkpoint_root: ${GEODIVE_CKPT_ROOT:-}
  results_root: ${GEODIVE_RESULTS_ROOT:-}
output: records/descent.npz
```

`GEODIVE_DATA_ROOT` is required. Empty optional checkpoint and result roots become `checkpoints` and `results` beneath the data root. A relative `output` is resolved beneath the result root. `${VAR}` and `${VAR:-default}` are expanded before validation; unresolved variables fail. Duplicate and unknown YAML keys fail.

The CLI accepts `--config` and only these common overrides: `--output`, `--seed`, `--device`, `--workers`, `--dry-run`, `--resume`, and `--overwrite`. Resume and overwrite are mutually exclusive.

## Stage schemas

- `DataConfig`: mode, dataset identities and revisions, instance metadata, caption preset, context roots, and example IDs.
- `TrainConfig`: task, profile, frozen-backbone model and LoRA settings, retrieval and bound losses, crop rule, optimizer, and trainer.
- `ExportCheckpointConfig`: input, output, old-key mapping, and adapter names.
- `CacheConfig`: mode, encoder, dataset, crop, ordering, batching, and optional source cache.
- `FitConfig`: head specification, folds, loss, sample sizes, optimizer, and cache.
- `DescentConfig`: fixed or adaptive mode, arms, budgets, tau grid, stop rank, folds, cache, head bundle, and record mode.
- `RerankConfig`: candidate universe, scorer, shortlist, budgets, records, and patch cache.
- `CompareConfig`: arm specification, maintained preset, timing flag, and arm parameters.
- `QualitativeConfig`: mine or export mode, case IDs, caps, imagery root, and head bundle.
- `ReportConfig`: bundle inputs, table emitters, inline ledgers, provenance, and publish policy.
- `FigureConfig`: asset IDs, input manifest, static root, and render tolerances.
- `VerifyConfig`: submitted or camera-ready profile, references, tolerances, and required checks.

`train_smoke.yaml` uses the same `TrainConfig` as `train.yaml`. Scientific variants remain YAML values rather than command-line flags or environment variables.

## Testing

Run the portable suite without external reference artifacts:

```bash
uv run --locked pytest -q
```

Run the reference-artifact checks with:

```bash
GEODIVE_REFERENCE_ROOT=/path/to/reference uv run --locked pytest -q -m reference
```

The reference root must contain `results/bound_cache/cropmid_final_dense20k.{npz,json}` and the required router, budget, and mechanism artifacts under `results_pull/unified_2026-08-28/`.

Reference head fits always run twice with the same seed and require identical state hashes. Frozen state hashes apply when the operating system, architecture, PyTorch version, Torch thread count, and reported BLAS/LAPACK libraries match the fixture fingerprint. Other platforms emit a warning and compare every final fit metric with an absolute tolerance of `0.005`.

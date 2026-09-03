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

The CLI accepts `--config` and only these common overrides: `--output`, `--seed`, `--device`, `--workers`, `--preset`, `--dry-run`, `--resume`, and `--overwrite`. Resume and overwrite are mutually exclusive.

## Stage schemas

- `DataConfig`: mode, dataset identities and revisions, instance metadata, caption preset, context roots, and example IDs.
- `TrainConfig`: task, profile, Git-10M split inputs, frozen-backbone model and LoRA settings, retrieval and bound losses, crop rule, optimizer, and trainer.
- `ExportCheckpointConfig`: input, output, old-key mapping, and adapter names.
- `CacheConfig`: mode, encoder, dataset, crop, ordering, batching, optional source cache, and site subsets.
- `FitConfig`: head specification or maintained head preset, folds, loss, sample sizes, optimizer, cache, and epochs.
- `DescentConfig`: fixed or adaptive mode, arms, budgets, tau grid, stop rank, folds, cache, head bundle, and record mode.
- `RerankConfig`: candidate universe, scorer, shortlist, budgets, records, and patch cache.
- `CompareConfig`: arm specification, maintained preset, timing flag, and arm parameters.
- `QualitativeConfig`: mine or export mode, case IDs, caps, imagery root, and head bundle.
- `ReportConfig`: bundle inputs, table emitters, inline ledgers, provenance, and publish policy.
- `FigureConfig`: asset IDs, input manifest, static root, and render tolerances.
- `VerifyConfig`: submitted or camera-ready profile, references, tolerances, and required checks.

`train_smoke.yaml` and `train_bound_smoke.yaml` use the same `TrainConfig` as `train.yaml`. `train_heldout_overlap.yaml` changes only the named split input from the paper recipe. Scientific variants remain YAML values rather than command-line flags or environment variables.

Fit blocks contain only protocol-wide optimization and sampling limits. Per-head negative sampling and TDM heap settings are immutable fields of the head registry.

Descent fit blocks use `seed_mode: labeled` to derive each stream from the seed, fold, and head label. The `image.tdm_paper` preset uses `seed_mode: base`, which resets every fold to the outer seed and is valid only for a TDM-only run.

Fit replay is state-hash exact on the recorded platform fingerprint. Other platforms require repeatable local states and final metrics within 0.005 absolute tolerance.

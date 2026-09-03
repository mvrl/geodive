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

The common CLI surface is `--config`, `--output`, `--seed`, `--device`, `--workers`, `--preset`, `--dry-run`, plus the mutually exclusive write modes `--resume` and `--overwrite`. `--preset NAME` replaces the YAML `preset` value before the selected block is validated; an unknown name reports the available catalog.

## Stage schemas

- `DataConfig`: mode, dataset identities and revisions, instance metadata, caption preset, context roots, and example IDs.
- `TrainConfig`: task, profile, Git-10M split inputs, frozen-backbone model and LoRA settings, retrieval and bound losses, crop rule, optimizer, and trainer.
- `ExportCheckpointConfig`: input, output, old-key mapping, and adapter names.
- `CacheConfig`: mode, encoder, dataset, crop, ordering, batching, optional source cache, and site subsets.
- `FitConfig`: head specification or head preset, folds, loss, sample sizes, optimizer, cache, and epochs.
- `DescentConfig`: fixed or adaptive mode, arms, budgets, tau grid or tau-source artifact, stop rank, folds, cache, head bundle, and record mode.
- `RerankConfig`: named preset, independent candidate universes, arms, shortlist, budgets, fixed and adaptive visited records, patch cache, batching, bootstrap count, and optional reference gate.
- `CompareConfig`: arm specification, maintained preset, timing flag, and arm parameters.
- `QualitativeConfig`: mine or export mode, case IDs, caps, imagery root, and head bundle.
- `ReportConfig`: bundle inputs, table emitters, inline ledgers, provenance, and publish policy.
- `FigureConfig`: asset IDs, input manifest, static root, and render tolerances.
- `VerifyConfig`: submitted or camera-ready profile, references, tolerances, and required checks.

`configs/report.yaml` and `configs/verify.yaml` default to `submitted`. Their `profile` field is the only configuration switch for the `camera_ready` artifact bundle. The report configuration may resolve its stable unified input prefix from `GEODIVE_UNIFIED_ROOT`; otherwise it uses `results_pull/unified` beneath `GEODIVE_DATA_ROOT`.

`train_smoke.yaml` and `train_bound_smoke.yaml` use the same `TrainConfig` as `train.yaml`. `train_heldout_overlap.yaml` changes only the named split input from the paper recipe. Scientific variants remain YAML values rather than command-line flags or environment variables.

Fit blocks contain only protocol-wide optimization and sampling limits. Per-head negative sampling and TDM heap settings are immutable fields of the head registry.

Descent fit blocks use `seed_mode: labeled` to derive each stream from the seed, fold, and head label. The `image.tdm_paper` preset uses `seed_mode: base`, which resets every fold to the outer seed and is valid only for a TDM-only run.

Fit replay is state-hash exact on the recorded platform fingerprint. Other platforms require repeatable local states and final metrics within 0.005 absolute tolerance.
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

## Canonical rerank gate

The default `paper.canonical` preset computes full-gallery MaxSim, cosine-top-200 MaxSim, and same-visited-set MaxSim. Fixed-budget replay reads `records/budget_sweep.records.npz`; adaptive replay reads `records/adaptive_maxsim.records.npz`. Both must contain CSR visits. The patch cache is the aligned float16 pair `caches/patches.{gallery,query}.npy`.

Run the gate from the repository root on the cluster:

```bash
GEODIVE_DATA_ROOT=/path/to/geodive-data \
GEODIVE_RESULTS_ROOT=/path/to/geodive-results \
uv run --locked geodive rerank --config configs/rerank.yaml --overwrite
```

`references/rerank/` beneath the data root must contain `exhaustive_maxsim.json`, `rerank_canonical.json`, `rerank_plain.json`, `rerank_maxsim.json`, `rerank_lowhigh_maxsim_cells.json`, `budget_sweep.json`, `adaptive_maxsim.json`, and `rerank_all_arms/summary.json`. Any missing or mismatched reference cell makes the command exit nonzero after writing the diagnostic summary.

# Pipeline runs

Run from the repository root. These commands validate every pipeline-stage entry point without opening data or starting GPU work:

```bash
uv run --locked --no-sync python run/cache.py --config run/configs/data_validate.yaml --dry-run
uv run --locked --no-sync python run/cache.py --config run/configs/cache_image.yaml --device cpu --dry-run
uv run --locked --no-sync python run/cache.py --config run/configs/cache_patches.yaml --device cpu --dry-run
uv run --locked --no-sync python run/fit.py --config run/configs/fit_image.yaml --device cpu --dry-run
uv run --locked --no-sync python run/descent.py --config run/configs/descent_router.yaml --device cpu --dry-run
uv run --locked --no-sync python run/rerank.py --config run/configs/rerank_canonical.yaml --device cpu --dry-run
uv run --locked --no-sync python run/compare.py --config run/configs/compare_otm.yaml --device cpu --dry-run
```

Remove `--dry-run` only after the prior stage has produced the required input.

| Order | Stage | Needs | Writes | Rough cost |
|---:|---|---|---|---|
| 1 | Paper dataset provenance check | The configured `datasets.instance_metadata` file | `manifests/data.json` with its size and hash | Seconds |
| 2 | Image cache | Evaluation imagery and instances plus the released adapter | `caches/image.npz` and `caches/image.json` | GPU-hours |
| 3 | Patch cache | Image cache, imagery, instances, and adapter | Gallery/query arrays and patch metadata beside its output stem | GPU-hours |
| 4 | Bound fit | Image or text cache | A head bundle below `heads/` | Minutes to hours |
| 5 | Descent | Cache and optional fitted heads | Summary plus record and optional head siblings | Minutes to hours |
| 6 | Rerank | Descent records, cache, and optional patch cache | Summary and rerank records | Up to about eight hours on one H100 for full visited MaxSim |
| 7 | Compare | Inputs listed by the selected preset | Preset-specific summary, records, and optional artifacts | Minutes to hours |

fit_image.yaml retains the legacy fit-sizeaware run_id, but head_spec: image.all fits all eight registered image heads.

The paper dataset provenance check opens only the configured instance metadata file. Dataset ids and revisions are recorded as provenance; this command does not inspect imagery, the split, the location index, or caption parquet files. Custom datasets do not run `data_validate.yaml`; begin with `cache_image.yaml`.

## Offline smoke chain

The complete CPU smoke chain needs no network, data bundle, or released checkpoint:

```bash
uv run --locked --no-sync python train/train.py --config train/config_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python run/cache.py --config run/configs/cache_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python run/cache.py --config run/configs/cache_patches_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python run/fit.py --config run/configs/fit_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python run/descent.py --config run/configs/descent_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python run/rerank.py --config run/configs/rerank_smoke.yaml --device cpu --dry-run
```

Remove `--dry-run` and execute the same commands in order: train → cache → patches → fit → descent → rerank. The cache feeds fit and descent; rerank consumes the descent records and patch cache.

The [root smoke-output checklist](../README.md#offline-smoke-chain) gives every consumable path. For chaining, the `caches/smoke` stem supplies its `.npz` and `.json` siblings, `caches/smoke.patches` supplies `.gallery.npy`, `.query.npy`, and `.patch.json`, descent supplies `.records.npz` and an optional `.heads.pt` beside its summary, and rerank supplies record and universe siblings beside its summary.

## Focused config reference

The YAML surface is strict: unknown or missing keys fail during typed loading. This table covers the fields whose units or modes are easy to confuse; it is not an exhaustive schema. Baseline and reranking acronyms use the [root glossary](../README.md#glossary).

| Field | Stage | Type and unit | Active modes | Empty/default meaning |
|---|---|---|---|---|
| `cap_frac` | Descent | Float fraction of all tree nodes in `(0, 1]` | Adaptive | Maximum adaptive cap; no empty form. |
| `target_reach` | Descent | Float percent in `[0, 100]` | Adaptive validation selection | Selects the first configured threshold that reaches this validation percentage; no empty form. |
| `tau_grid` | Descent | List of unique finite float thresholds | Adaptive | `[]` requires a non-empty `tau_source`; fixed mode does not use the grid. |
| `tau_source` | Descent | String path to a prior summary | Adaptive | `''` uses the configured `tau_grid`; if both are empty in adaptive mode, validation fails. |
| `record_mode` | Descent | Enum: `scalar` or `visited_csr` | Fixed and adaptive | `scalar` writes scalar rows; `visited_csr` also retains visited-set CSR data. No empty form. |
| `gallery_residency` | Rerank | Enum: `device` or `streaming` | Patch-backed MaxSim | Places the patch gallery on the selected device or streams host batches. No empty form. |
| `candidate_universes` | Rerank | List drawn from `full_gallery`, `cosine_shortlist` | Direct MaxSim evaluation | `[]` selects no direct MaxSim universe and requires `records` or `adaptive_records`. |
| `query_batch` | Rerank | Positive integer queries per direct-MaxSim batch | Direct MaxSim | Required by shipped recipes; no empty form. |
| `gallery_batch` | Rerank | Positive integer gallery items per full-gallery chunk | `full_gallery` | Defaults to `256`; no empty form. |
| `visited_batch` | Rerank | Positive integer visited-record queries per batch | Record-selected MaxSim | Defaults to `32`; no empty form. |
| `candidate_batch` | Rerank | Positive integer candidates per MaxSim scoring chunk | Shortlist and record-selected MaxSim | Defaults to `64`; no empty form. |
| `folds.k` or comparison `parameters.k` | Fit, descent, compare | Positive integer fold count | Cross-validation | Descent defaults to `3`; this is not a retrieval cutoff. |
| `k_values` | Descent, rerank, compare | List of positive integer retrieval cutoffs | Metric reporting | Descent and rerank default to `[1, 5, 10]`; this is not a fold count. |
| Variance `k` | Descent variance selection/output | Dimensionless float scale multiplier | Variance-head arms | Multiplies the predicted scale; it is neither a fold count nor a retrieval cutoff. |

A candidate universe is the gallery-item set scored by MaxSim for one query. The configured values are `full_gallery` and `cosine_shortlist`. Visited-set scoring is selected by `records` or `adaptive_records`, not `candidate_universes`.

### Empty and null sentinels

Empty string, empty list, and null are field-specific values rather than interchangeable spellings:

| Sentinel field | Meaning enforced by the current loader or runner |
|---|---|
| `reference_root: ''` | Disable the rerank reference gate. |
| `records: ''` / `adaptive_records: ''` | The corresponding fixed/adaptive record source is absent. At least one record source or candidate universe is still required. |
| `tau_source: ''` | Defer to `tau_grid` in adaptive mode; an empty grid and empty source together are invalid there. |
| `head_bundle: ''` / `baseline_head_bundle: ''` | No fitted bundle is loaded; stages that support local fitting fit their registered heads. |
| Text encoder `checkpoint: ''` / `pretrained: ''` | Omit that optional encoder-registry argument. |
| `source_cache: ''` | Select no upstream cache for image-cache mode; patch-cache mode rejects it. |
| `patch_cache: ''` | No patch cache or MaxSim scorer is available; a direct candidate universe therefore cannot be selected. |
| `candidate_universes: []` | Select no direct MaxSim universe; a fixed or adaptive record source must be present. |
| `budget_pcts: []` | Select no fixed-budget grid. This is valid for adaptive descent or rerank runs without fixed records, but invalid for fixed descent or fixed record replay. |
| `tau_grid: []` | Supply thresholds through non-empty `tau_source` in adaptive mode; fixed mode ignores the grid. |
| `arms: []` | Select no record arms. This is valid only when no record source is configured, such as direct-universe reranking. |
| `case_ids: []` | Export every case in the reviewed qualitative manifest. |
| `num_queries: null` / `gallery_size: null` | Apply no query-count cap / use the full gallery. |
| `tag_vocab: null` | Disable category reporting and record `categories_source: disabled`. |
| `max_train_samples: null` / `max_val_samples: null` | Apply no training/validation sample cap. |
| Comparison `query_limit: null` | Evaluate every available query. |

Null is typed absence only for the named nullable keys above; it is not a general default for other fields.

## Text queries

Text retrieval starts from an externally prepared caption parquet. Run one `text_cache_*.yaml`, then optional `text_subset_s74.yaml`, a `text_descent_*.yaml`, `text_rerank_gallery_s74.yaml`, and a `text_compare_*.yaml`. Here, `s74` means the 74-site text subset. Comparison presets select parameter schemas rather than datasets, so repoint the explicit cache and output paths for another dataset.

The captions were short descriptions of query crops enriched with settlement, land-cover, and tag context. They were generated offline with the old caption pipeline before this repository was prepared. That pipeline is preserved in `mvrl/boundeo` at tag `archive/geodive-submission-2026-09-01` under `src/data_pipeline/caption.py`. Earlier research versions are preserved at tag `archive/boundeo_baseline_2026-07-30` under `scripts/cir_caption_mini.py`, `scripts/cir_caption_batch_manifest.py`, `scripts/cir_caption_accept.py`, and `scripts/build_context_labels.py`.

## Comparison notes

Current preset tokens have stage-specific roles:

| Role | Current values | Effect |
|---|---|---|
| Image descent labels | `image.adaptive_maxsim`, `image.adaptive_fine`, `image.budget_sweep`, `image.direct_l2_control`, `image.mechanism_arms`, `image.router_all_arms`, `image.tdm_paper` | Free-form provenance copied into descent output metadata. |
| Text descent/rerank labels | `text.ablation_s74`, `text.adaptive_s74`, `text.gallery_s74_ext`, `text.tower_s74` | Free-form provenance copied into descent or rerank output metadata. |
| Smoke labels | `smoke.chain` | Free-form provenance shared by the smoke descent and rerank recipes. |
| Paper rerank labels | `paper.adaptive`, `paper.canonical`, `paper.exhaustive`, `paper.visited` | Free-form provenance copied into rerank output metadata. |
| Registered comparison dispatch | `adapter_overlap.paper`, `baselines.paper`, `cascade.paper`, `mechanisms.admissibility`, `mechanisms.paper`, `otm.image_fullgrid`, `otm.image_sizeaware_control`, `otm.text_s74`, `rl_pointer.image_ninecell`, `rl_pointer.text_s74`, `sampled_target_bias.paper`, `synthetic_depth.paper`, `systems.paper`, `tdm.paper`, `vas.paper_fullgrid`, `zoomeye.llava_caption_first_tiles4`, `zoomeye.qwen3_caption_first_tiles4` | Validated registry keys that select comparison code and an exact parameter schema. |

The external `ann_query_seconds.json` input was measured in the research tree by `scripts/ann_query_seconds.py` with FAISS CPU (`IndexIVFFlat` and `IndexHNSWFlat`).

The image OTM configs share fixed defaults in the typed loader and differ only in their budget grid. Every resolved value appears in `--dry-run` output. `descent_router.yaml` uses labeled per-fold TDM seeds; `descent_tdm_paper.yaml` uses the published outer-seed mapping.

<!-- dev-only:start -->
The fixed resolutions are tested in `tests/unit/test_resolved_configs.py`.
<!-- dev-only:end -->

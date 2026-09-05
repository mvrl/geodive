# Pipeline runs

Run from the repository root. Every entry point below accepts `--dry-run`, which resolves the recipe
without opening data or starting GPU work:

```bash
uv run python run/cache.py   --config run/configs/data_validate.yaml --dry-run
uv run python run/cache.py   --config run/configs/cache_image.yaml --device cpu --dry-run
uv run python run/cache.py   --config run/configs/cache_patches.yaml --device cpu --dry-run
uv run python run/fit.py     --config run/configs/fit_image.yaml --device cpu --dry-run
uv run python run/descent.py --config run/configs/descent_router.yaml --device cpu --dry-run
uv run python run/rerank.py  --config run/configs/rerank_visited.yaml --device cpu --dry-run
uv run python run/compare.py --config run/configs/compare_otm.yaml --device cpu --dry-run
```

**This block checks entry points; it is not a pipeline.** These recipes do not all feed one another.
The connected image chain is in the [root guide](../README.md#run-the-image-pipeline): image cache,
patch cache, `descent_router.yaml`, `descent_router_visited.yaml`, then `rerank_visited.yaml`. Only
that order is guaranteed to consume its predecessor's output.

| Stage | Needs | Writes | Rough cost |
|---|---|---|---|
| Dataset check | The configured `datasets.instance_metadata` file | `manifests/data.json` with its size and hash | Seconds |
| Image cache | Evaluation imagery and instances plus the released adapter | `caches/image.npz` and `caches/image.json` | GPU-hours |
| Patch cache | Image cache, imagery, instances, and adapter | Gallery/query arrays and patch metadata beside its output stem | GPU-hours |
| Bound fit | Image or text cache | A head bundle below `heads/` | Minutes to hours |
| Descent | Cache and optional fitted heads | Summary plus record and optional head siblings | Minutes to hours |
| Rerank | Descent records, cache, and optional patch cache | Summary and rerank records | Depends on shortlist width |
| Compare | Inputs listed by the selected preset | Preset-specific summary, records, and optional artifacts | Minutes to hours |

Descent fits its own heads when `head_bundle` is empty, so a separate bound fit is optional.
`fit_image.yaml` fits all eight registered image heads (`head_spec: image.all`).

The patch cache stores unit-normalized gallery and query tokens as fp16 arrays. Tokens are
normalized in fp32 before the cast. MaxSim sums the maximum patch cosine for each query token;
cache validation checks a bounded sample of token norms from each memory-mapped array.

Reranking a visited set requires a producer that wrote `record_mode: visited_csr`; a producer that
recorded scalars only cannot feed it.
`arms` selects fixed replay arms from `records`; `adaptive_arms` selects adaptive replay arms from
`adaptive_records`. Each source must contain every name in its corresponding list.
Visited MaxSim scores the cosine top-`shortlist` inside each visited set. `rerank_visited.yaml` and
`rerank_adaptive.yaml` use 200. Scoring the whole visited set requires a width at least as large as
the largest visited set.

The dataset check opens only the configured instance metadata file. It records the dataset ids and
revisions in the manifest; it does not inspect imagery, the split, the location index, or
caption parquet files. Custom datasets skip `data_validate.yaml` and begin with `cache_image.yaml`.

## Focused config reference

`dataset` selects a registered dataset builder or one directory name below `$GEODIVE_DATA_ROOT`. Directory datasets use the imagery and instance-metadata layout described in the [root guide](../README.md#data-layout). `dataset_options` is a mapping validated by the selected builder and must be `{}` for directory datasets.

The YAML surface is strict: unknown or missing keys fail during typed loading. This table covers the fields whose units or modes are easy to confuse; it is not an exhaustive schema. Baseline and reranking acronyms use the [root glossary](../README.md#glossary).

| Field | Stage | Type and unit | Active modes | Empty/default meaning |
|---|---|---|---|---|
| `dataset` | Cache | Registered dataset builder name or one directory name below `$GEODIVE_DATA_ROOT` | All | Required; no empty form. |
| `encoder` | Cache | Checkpoint path string or registry mapping with `type`, `model_name`, `pretrained`, and `checkpoint` | Image and patch | Strings resolve below the checkpoint root; mapping checkpoint paths accept `results:` and `checkpoint:`. Empty `pretrained` and `checkpoint` mapping values omit those arguments. Patch mode requires `type: checkpoint`. |
| `encoder.image_size` | Cache | Positive integer pixels per side | `type: checkpoint` mapping | Defaults to `224`; `cache_image_lores96.yaml` uses `96`. OpenCLIP uses its native preprocessing. |
| `dataset_options` | Cache | Mapping validated by the selected dataset builder | Registered builders | Defaults to `{}`; directory datasets accept only `{}`. |
| `cap_frac` | Descent | Float fraction of all tree nodes in `(0, 1]` | Adaptive | Maximum adaptive cap; no empty form. |
| `target_reach` | Descent | Float percent in `[0, 100]` | Adaptive validation selection | Sorts thresholds numerically and selects the smallest that reaches the target. Otherwise selects the threshold with greatest measured reach and records `cleared_target: false`. |
| `tau_grid` | Descent | List of unique finite float thresholds | Adaptive | `[]` requires a non-empty `tau_source`; fixed mode does not use the grid. |
| `tau_source` | Descent | String path to a prior summary | Adaptive | `''` uses the configured `tau_grid`; if both are empty in adaptive mode, validation fails. |
| `record_mode` | Descent | Enum: `scalar` or `visited_csr` | Fixed and adaptive | `scalar` writes scalar rows; `visited_csr` also retains visited-set CSR data. No empty form. |
| `gallery_residency` | Rerank | Enum: `device` or `streaming` | Patch-backed MaxSim | Places the patch gallery on the selected device or streams host batches. No empty form. |
| `candidate_universes` | Rerank | List drawn from `full_gallery`, `cosine_shortlist` | Direct MaxSim evaluation | `[]` selects no direct MaxSim universe and requires `records` or `adaptive_records`. |
| `arms` / `adaptive_arms` | Rerank | Lists of unique non-empty arm names | Fixed / adaptive visited replay | Each list must be non-empty when its corresponding `records` / `adaptive_records` source is set. `adaptive_arms` defaults to `[]`. |
| `shortlist` | Rerank | Positive integer candidates per query | Cosine-shortlist and visited-set MaxSim | Defaults to `200`; limits cosine candidates within the selected universe or visited set. |
| `query_batch` | Rerank | Positive integer queries per direct-MaxSim batch | Direct MaxSim | Required by shipped recipes; no empty form. |
| `gallery_batch` | Rerank | Positive integer gallery items per full-gallery chunk | `full_gallery` | Defaults to `256`; no empty form. |
| `visited_batch` | Rerank | Positive integer visited-record queries per batch | Record-selected MaxSim | Defaults to `32`; no empty form. |
| `candidate_batch` | Rerank | Positive integer candidates per MaxSim scoring chunk | Shortlist and record-selected MaxSim | Defaults to `64`; no empty form. |
| `folds.k` or comparison `parameters.k` | Fit, descent, compare | Integer fold count at least 2 | Cross-validation | Descent defaults to `3`; this is not a retrieval cutoff. |
| `k_values` | Descent, rerank, compare | List of positive integer retrieval cutoffs | Metric reporting | Descent and rerank default to `[1, 5, 10]`; this is not a fold count. |
| Variance `k` | Descent variance selection/output | Dimensionless float scale multiplier | Variance-head arms | Multiplies the predicted scale; it is neither a fold count nor a retrieval cutoff. |
| `seed`, `sampling_seed`, `subset_seed` | Cache | Integer random seed | Image sampling, text sampling, site subsetting | `run/cache.py --seed` sets whichever of these fields the recipe carries, plus `run_seed`. |
| `run_seed` | Train, ZoomEye compare | Integer seed or record label | Training randomness; ZoomEye record labels | Training accepts `--seed`; ZoomEye reads the YAML value as a record label, not an inference RNG setting. |
| `parameters.seeds` and named seed fields | Compare | Seed grid or integer seed | Preset-specific randomness | Set these in YAML; `run/compare.py` has no `--seed`. Presets also use `draw_seed`, `bootstrap_seed`, `sampling_seed`, or `sensitivity_seeds` under `parameters`. |
| `parameters.epochs` | Compare | Positive integer fitting epochs | `mechanisms.paper`, `mechanisms.admissibility` | Required in both presets; `compare_mechanisms.yaml` and `compare_mechanism_admissibility.yaml` set `400`. |

A candidate universe is the gallery-item set scored by MaxSim for one query. The configured values are `full_gallery` and `cosine_shortlist`. Visited-set scoring is selected by `records` or `adaptive_records`, not `candidate_universes`.

### Empty and null sentinels

Empty string, empty list, and null are field-specific values rather than interchangeable spellings:

| Sentinel field | Meaning enforced by the current loader or runner |
|---|---|
| `records: ''` / `adaptive_records: ''` | The corresponding fixed/adaptive record source is absent. At least one record source or candidate universe is still required. |
| `tau_source: ''` | Defer to `tau_grid` in adaptive mode; an empty grid and empty source together are invalid there. |
| `head_bundle: ''` / `baseline_head_bundle: ''` | No fitted bundle is loaded; stages that support local fitting fit their registered heads. |
| Text encoder `checkpoint: ''` / `pretrained: ''` | Omit that optional encoder-registry argument. |
| `source_cache: ''` | Select no upstream cache for image-cache mode; patch-cache mode rejects it. |
| `patch_cache: ''` | No patch cache or MaxSim scorer is available; a direct candidate universe therefore cannot be selected. |
| `candidate_universes: []` | Select no direct MaxSim universe; a fixed or adaptive record source must be present. |
| `budget_pcts: []` | Select no fixed-budget grid. This is valid for adaptive descent or rerank runs without fixed records, but invalid for fixed descent or fixed record replay. |
| `tau_grid: []` | Supply thresholds through non-empty `tau_source` in adaptive mode; fixed mode ignores the grid. |
| `arms: []` / `adaptive_arms: []` | Select no fixed / adaptive record arms. Each empty list is valid only when its corresponding record source is absent. |
| `num_queries: null` / `gallery_size: null` | Apply no query-count cap / use the full gallery. |
| `tag_vocab: null` | Disable category reporting and record `categories_source: disabled`. |
| `max_train_samples: null` / `max_val_samples: null` | Apply no training/validation sample cap. |
| Comparison `query_limit: null` | Evaluate every available query. |

Null is typed absence only for the named nullable keys above; it is not a general default for other fields.

## Text queries

Start with `cache_image_*.yaml`, then run the matching `text_cache_*.yaml`.
The image recipe encodes the gallery and crop queries with the matching OpenCLIP image tower.
Text caching copies those gallery embeddings and encodes caption queries. Both caches are written
below `$GEODIVE_RESULTS_ROOT`.

```bash
uv run python run/cache.py --config run/configs/cache_image_adapted.yaml
uv run python run/cache.py --config run/configs/text_cache_adapted.yaml
```

| Text recipe | Image recipe | Image-gallery cache |
|---|---|---|
| `text_cache_adapted.yaml` | `cache_image_adapted.yaml` | `caches/image_adapted` |
| `text_cache_clip.yaml` | `cache_image_clip.yaml` | `caches/image_clip` |
| `text_cache_georsclip.yaml` | `cache_image_georsclip.yaml` | `caches/image_georsclip` |
| `text_cache_openclip.yaml` | `cache_image_openclip.yaml` | `caches/image_openclip` |
| `text_cache_remoteclip.yaml` | `cache_image_remoteclip.yaml` | `caches/image_remoteclip` |
| `text_cache_siglip2.yaml` | `cache_image_siglip2.yaml` | `caches/image_siglip2` |

The adapted recipe also needs `results:train/text/georsclip_git10m.pt` from `train/config_text.yaml`.
GeoRSCLIP and RemoteCLIP require the checkpoints named in their `encoder` mappings under
`$GEODIVE_CKPT_ROOT`, at `encoders/RS5M_ViT-L-14.pt` and `encoders/RemoteCLIP-ViT-L-14.pt`.
All six recipes read `$GEODIVE_DATA_ROOT/captions/dense20k_v8.parquet` with `caption`, `anchor_tile_id`,
the configured `category_column` (`sample_label`), and `query_id_column` (`inst_local_id`).
Its index must convert to integer row identities, and usable anchors must belong to the gallery.
These captions are supplied inputs; no command generates them.

Run `text_cache_adapted.yaml` → `text_subset_s74.yaml` → `text_descent_gallery_s74.yaml` →
`text_rerank_gallery_s74.yaml`. The subset selects 74 quadtree roots and requires at least that many.
It is required because the shipped text descent and rerank recipes read `caches/text_adapted_s74`.
The gallery descent writes `descent/gallery_s74_ext.records.npz` with `record_mode: visited_csr`.
The tower and ablation descents write scalars and cannot supply the visited records the reranker reads.
For another encoder, repoint the subset's `source_cache`, downstream `cache`, rerank `records`, and
each `output`; comparison caches live under `parameters.cache`.

## Comparison notes

The cascade reads `parameters.cheap_cache`, an image-cache stem whose `node_emb` and `query_emb`
provide the cheap gallery and queries. `cache_image_lores96.yaml` runs the released checkpoint at
96 pixels over the same gallery and query crops as `cache_image.yaml`. The comparison requires the
same ordered node ids, query ids, target indices, categories, and areas in both caches. Its summary
identifies the cheap encoder as `lores96`; the configured FLOP and latency ratios set its cost.

```bash
uv run python run/cache.py --config run/configs/cache_image.yaml
uv run python run/cache.py --config run/configs/cache_image_lores96.yaml
uv run python run/compare.py --config run/configs/compare_cascade.yaml
```

`zoomeye.manifest` rebuilds the image cache's evaluation sample from its dataset, sampling, and crop
metadata. Image caches record the dataset builder and its options alongside these settings. The
producer verifies gallery and query alignment, selects `parameters.subset_size` queries with
`parameters.selection_seed`, and hashes their RGB crops. Selection covers sites first, permits two
queries per site, then relaxes that cap only when needed. It balances depth, within-depth area
quartiles, and category buckets; categories represented fewer than five times become `other_rare`.

```bash
uv run python run/cache.py --config run/configs/cache_image.yaml
uv run python run/compare.py --config run/configs/compare_zoomeye_manifest.yaml
uv run python run/compare.py --config run/configs/compare_zoomeye_llava.yaml
```

The manifest recipe writes `compare/zoomeye_500.manifest.jsonl` and a summary at
`compare/zoomeye_500.json` with hashes, a stratification audit, and selection exceptions. Both ZoomEye
comparison recipes read that artifact; `compare_zoomeye_qwen3.yaml` selects the other endpoint model.
The [launcher guide](../launch/README.md) describes the manifest fields and serving prerequisites.

Current preset tokens have stage-specific roles:

| Role | Current values | Effect |
|---|---|---|
| Image descent labels | `image.adaptive_maxsim`, `image.adaptive_fine`, `image.budget_sweep`, `image.direct_l2_control`, `image.mechanism_arms`, `image.router_all_arms`, `image.tdm_paper` | Free-form labels copied into descent output metadata. |
| Text descent/rerank labels | `text.ablation_s74`, `text.adaptive_s74`, `text.gallery_s74_ext`, `text.tower_s74` | Free-form labels copied into descent or rerank output metadata. |
| Paper rerank labels | `paper.adaptive`, `paper.canonical`, `paper.exhaustive`, `paper.visited` | Free-form labels copied into rerank output metadata. |
| Registered comparison dispatch | `baselines.paper`, `cascade.paper`, `mechanisms.admissibility`, `mechanisms.paper`, `otm.image_fullgrid`, `otm.image_sizeaware_control`, `otm.text_s74`, `rl_pointer.image_ninecell`, `rl_pointer.text_s74`, `sampled_target_bias.paper`, `tdm.paper`, `vas.paper_fullgrid`, `zoomeye.manifest`, `zoomeye.llava_caption_first_tiles4`, `zoomeye.qwen3_caption_first_tiles4` | Validated registry keys that select comparison code and an exact parameter schema. |

### Pointer recipe

The pointer recipes expose `budget_pcts: [5, 10, 25]`, `max_depth: 4`, `states_per_bin: 32`,
`oracle_horizon_pct: 25`, and `tie_prevalence_threshold: 0.001` under `parameters`. The budget order
and depth define the checkpoint feature vocabulary. `states_per_bin` limits sampled oracle states in
each progress interval, `oracle_horizon_pct` sets the maximal oracle trace budget as a percentage of
the forest, and `tie_prevalence_threshold` selects canonical targets when measured tie prevalence is
at or below the threshold and uniform exact-argmax targets above it. Omitted keys resolve to these
defaults; configuration loading and `--dry-run` validate them, and the dry-run protocol reports the
resolved threshold.

`PointerPolicy.forward_logits(node_features, state_features, mask)` returns masked frontier logits
for imitation training and evaluation; the imitation objective does not train the policy's
`value_head` parameters.

### Reproducibility limit of the pointer comparison

Rerunning the behaviour-cloned pointer does not reproduce recorded rows exactly. A one-cell rerun
differed from the recorded records in 244 of 5,718 rows. The residual comes from unpinned CUDA
training. Treat pointer
records as reproducible in distribution rather than row for row, and compare summary metrics rather
than individual rows. Pinning it would require deterministic algorithms, TF32 disabled and fixed
dropout streams throughout training, plus a full retrain; that protocol is not applied here.

`compare_otm.yaml` (`otm.image_fullgrid`) initializes `direct_pinball`.
`compare_otm_control.yaml` (`otm.image_sizeaware_control`) initializes `sizeaware` and uses the smaller
budget grid. Both recipes specify their fit parameters explicitly. `descent_router.yaml` uses labeled
per-fold TDM seeds; `descent_tdm_paper.yaml` uses each outer seed directly.

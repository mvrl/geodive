# Evaluation

Run from the repository root. These commands validate every evaluation entry point without opening data or starting GPU work:

```bash
uv run --locked --no-sync python eval/cache.py --config eval/configs/data_validate.yaml --dry-run
uv run --locked --no-sync python eval/cache.py --config eval/configs/cache_image.yaml --device cpu --dry-run
uv run --locked --no-sync python eval/cache.py --config eval/configs/cache_patches.yaml --device cpu --dry-run
uv run --locked --no-sync python eval/fit.py --config eval/configs/fit_image.yaml --device cpu --dry-run
uv run --locked --no-sync python eval/descent.py --config eval/configs/descent_router.yaml --device cpu --dry-run
uv run --locked --no-sync python eval/rerank.py --config eval/configs/rerank_canonical.yaml --device cpu --dry-run
uv run --locked --no-sync python eval/compare.py --config eval/configs/compare_otm.yaml --device cpu --dry-run
```

Remove `--dry-run` only after the prior stage has produced the required input.

| Order | Stage | Needs | Writes | Rough cost |
|---:|---|---|---|---|
| 1 | Metadata check | The configured `datasets.instance_metadata` file | `manifests/data.json` with its size and hash | Seconds |
| 2 | Image cache | Evaluation imagery and instances plus the released adapter | `caches/image.npz` and `caches/image.json` | GPU-hours |
| 3 | Patch cache | Image cache, imagery, instances, and adapter | Gallery/query arrays and patch metadata beside its output stem | GPU-hours |
| 4 | Bound fit | Image or text cache | A head bundle below `heads/` | Minutes to hours |
| 5 | Descent | Cache and optional fitted heads | Summary plus record and optional head siblings | Minutes to hours |
| 6 | Rerank | Descent records, cache, and optional patch cache | Summary and rerank records | Up to about eight hours on one H100 for full visited MaxSim |
| 7 | Compare | Inputs listed by the selected preset | Preset-specific summary, records, and optional artifacts | Minutes to hours |

The metadata check opens only the configured instance metadata file. Dataset ids and revisions are recorded as provenance; this command does not inspect imagery, the split, the location index, or caption parquet files.

## Offline smoke chain

The complete CPU smoke chain needs no network, data bundle, or released checkpoint:

```bash
uv run --locked --no-sync python train/train.py --config train/config_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python eval/cache.py --config eval/configs/cache_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python eval/cache.py --config eval/configs/cache_patches_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python eval/fit.py --config eval/configs/fit_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python eval/descent.py --config eval/configs/descent_smoke.yaml --device cpu --dry-run
uv run --locked --no-sync python eval/rerank.py --config eval/configs/rerank_smoke.yaml --device cpu --dry-run
```

Remove `--dry-run` and execute the same commands in order: train → cache → patches → fit → descent → rerank. The cache feeds fit and descent; rerank consumes the descent records and patch cache.

## Text queries

Text retrieval starts from an externally prepared caption parquet. Run one `text_cache_*.yaml`, then optional `text_subset_s74.yaml`, a `text_descent_*.yaml`, `text_rerank_gallery_s74.yaml`, and a `text_compare_*.yaml`. Here, `s74` means the 74-site text subset. Comparison presets select parameter schemas rather than datasets, so repoint the explicit cache and output paths for another dataset.

The captions were short descriptions of query crops enriched with settlement, land-cover, and tag context. They were generated offline with the old caption pipeline before this repository was prepared. That pipeline is preserved in `mvrl/boundeo` at tag `archive/geodive-submission-2026-09-01` under `src/data_pipeline/caption.py`. Earlier research versions are preserved at tag `archive/boundeo_baseline_2026-07-30` under `scripts/cir_caption_mini.py`, `scripts/cir_caption_batch_manifest.py`, `scripts/cir_caption_accept.py`, and `scripts/build_context_labels.py`.

## Comparison notes

The external `ann_query_seconds.json` input was measured in the research tree by `scripts/ann_query_seconds.py` with FAISS CPU (`IndexIVFFlat` and `IndexHNSWFlat`).

The image OTM configs share fixed defaults in the typed loader and differ only in their budget grid. Every resolved value appears in `--dry-run` output. `descent_router.yaml` uses labeled per-fold TDM seeds; `descent_tdm_paper.yaml` uses the published outer-seed mapping.

<!-- dev-only:start -->
The fixed resolutions are tested in `tests/unit/test_resolved_configs.py`.
<!-- dev-only:end -->

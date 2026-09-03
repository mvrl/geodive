# Evaluation

Run from the repository root. The commands below cover every evaluation stage without opening data or starting GPU work:

```bash
uv run --locked python eval/cache.py --config eval/configs/data_validate.yaml --dry-run
uv run --locked python eval/cache.py --config eval/configs/cache_image.yaml --device cpu --dry-run
uv run --locked python eval/cache.py --config eval/configs/cache_patches.yaml --device cpu --dry-run
uv run --locked python eval/fit.py --config eval/configs/fit_image.yaml --device cpu --dry-run
uv run --locked python eval/descent.py --config eval/configs/descent_router.yaml --device cpu --dry-run
uv run --locked python eval/rerank.py --config eval/configs/rerank_canonical.yaml --device cpu --dry-run
uv run --locked python eval/compare.py --config eval/configs/compare_otm.yaml --device cpu --dry-run
```

Remove `--dry-run` only after the prior stage has produced the required input.

| Order | Stage | Needs | Writes | Rough cost |
|---:|---|---|---|---|
| 1 | Data manifest | The one `datasets.instance_metadata` file | `manifests/data.json` with its size and hash | Seconds to minutes |
| 2 | Image cache | Dense20K imagery and instances plus the released adapter | `caches/image.npz` and `caches/image.json` | GPU-hours |
| 3 | Patch cache | Image cache, imagery, instances, and adapter | Gallery/query arrays and patch metadata beside its output stem | GPU-hours |
| 4 | Bound fit | Image or text cache | A head bundle below `heads/` | Minutes to hours |
| 5 | Descent | Cache and optional fitted heads | Summary plus record and optional head siblings | Minutes to hours |
| 6 | Rerank | Descent records, cache, and optional patch cache | Summary and rerank records | Up to about eight hours on one H100 for full visited MaxSim |
| 7 | Compare | Inputs listed by the selected preset | Preset-specific summary, records, and optional artifacts | Minutes to hours |

The external `ann_query_seconds.json` input for Compare was measured in the research tree by `scripts/ann_query_seconds.py` with FAISS CPU (`IndexIVFFlat` and `IndexHNSWFlat`).

The data-manifest stage intentionally validates only the configured instance metadata file. Dataset ids and revisions are recorded as provenance; this command does not inspect imagery, captions, the split, or the location index.

For executable local smoke work, use `cache_smoke.yaml`, then `cache_patches_smoke.yaml`, `fit_smoke.yaml`, and `fit_all_smoke.yaml`. Full descent, rerank, and comparison configs need real caches.

Text retrieval starts from an externally prepared caption parquet. The supported order is one `text_cache_*.yaml`, optional `text_subset_s74.yaml`, `text_descent_*.yaml`, `text_rerank_gallery_s74.yaml`, and `text_compare_*.yaml`. Caption-model inference and context construction are not shipped as executable recipes.

The image OTM configs share fixed defaults in the typed loader and differ only in their budget grid. Every resolved value is pinned. Two TDM seed mappings remain intentional: `descent_router.yaml` uses labeled per-fold seeds, while `descent_tdm_paper.yaml` uses the published outer-seed mapping.
<!-- dev-only:start -->
The pins live in `tests/unit/test_resolved_configs.py`.
<!-- dev-only:end -->

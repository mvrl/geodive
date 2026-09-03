# Evaluation

Each script loads one small YAML from `configs/` and calls a library runner.

| File | Purpose |
|---|---|
| `cache.py` | Validate data or build image, patch, and text caches. |
| `fit.py` | Fit reusable bound-head bundles. |
| `descent.py` | Evaluate fixed, adaptive, and text descent. |
| `rerank.py` | Evaluate plain and MaxSim reranking on matched cohorts. |
| `compare.py` | Evaluate baselines, policies, mechanisms, systems, and controls. |
| `configs/cache_*.yaml` | Image, patch, and text cache recipes. |
| `configs/fit_*.yaml` | Bound-fitting recipes. |
| `configs/descent_*.yaml` | Image descent recipes. |
| `configs/rerank_*.yaml` | Image reranking recipes. |
| `configs/compare_*.yaml` | Comparison recipes. |
| `configs/text_*.yaml` | Text preparation, cache, descent, rerank, and comparison recipes. |

```bash
uv run --locked python eval/cache.py --config eval/configs/cache_image.yaml --device cpu
uv run --locked python eval/fit.py --config eval/configs/fit_image.yaml --device cpu
uv run --locked python eval/descent.py --config eval/configs/descent_router.yaml --device cpu
uv run --locked python eval/rerank.py --config eval/configs/rerank_canonical.yaml --device cpu
uv run --locked python eval/compare.py --config eval/configs/compare_otm.yaml --device cpu
```

Two TDM seed mappings are intentional: `descent_router.yaml` uses labeled per-fold seeds, while `descent_tdm_paper.yaml` ships `image.tdm_paper` with the outer-seed mapping required by the published TDM cells.

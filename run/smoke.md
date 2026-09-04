# Offline smoke chain

This CPU chain constructs its own tiny backbone, images, queries, and tree. It needs no network, no
external data, and no released checkpoint. It exists to exercise every stage boundary quickly, not to
produce a meaningful retrieval result.

Validate all six stages first:

```bash
uv run python train/train.py --config train/config_smoke.yaml --device cpu --dry-run
uv run python run/cache.py   --config run/configs/cache_smoke.yaml --device cpu --dry-run
uv run python run/cache.py   --config run/configs/cache_patches_smoke.yaml --device cpu --dry-run
uv run python run/fit.py     --config run/configs/fit_smoke.yaml --device cpu --dry-run
uv run python run/descent.py --config run/configs/descent_smoke.yaml --device cpu --dry-run
uv run python run/rerank.py  --config run/configs/rerank_smoke.yaml --device cpu --dry-run
```

Remove `--dry-run` and run the same commands in order to execute train, cache, patches, fit, descent,
and rerank. The cache feeds fit and descent; rerank consumes the descent records and the patch cache.
All outputs stay below `$GEODIVE_RESULTS_ROOT`.

The consumable outputs are:

- Train: `train/image-smoke/released.ckpt` with `train/image-smoke/resolved.json`.
- Image cache: `caches/smoke.npz` with `caches/smoke.json`.
- Patch cache: `caches/smoke.patches.gallery.npy`, `caches/smoke.patches.query.npy`, and `caches/smoke.patches.patch.json`.
- Fit: `heads/sizeaware-smoke.pt`.
- Descent: `descent/smoke.json` with `descent/smoke.records.npz` and `descent/smoke.heads.pt`.
- Rerank: `rerank/smoke.json` with `rerank/smoke.records.npz` and `rerank/smoke.universes.npz`.

The five post-training commands normally print no success line; verify the listed files instead.

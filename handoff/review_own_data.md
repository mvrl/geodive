# Cold read: bring-your-own-data path

Tree: `/Users/hamzaiqbal/grad/geodive_shareable_preview` (preview of the stripped shareable tree).
Lens: data and config contract. Read-only except `uv sync --locked --all-extras` and
`uv run --locked --no-sync ... --dry-run/--help`, all of which succeeded.

Persona: a researcher with their own satellite tiles, their own crops, and their own
ground truth, who wants cache -> fit -> descent on that data and does not care about
reproducing the paper.

---

## What already works, so it is not repeated below

- The three deployment roots (`geodive/io.py:29-37`) are the whole environment surface.
  Nothing else in the library reads the environment except `VLLM_API_KEY`.
- `--dry-run` prints the fully merged, root-resolved config (`geodive/script.py:48-52`),
  so defaults that live in the `*_DEFAULTS` dicts are at least *discoverable* by running
  the command. `eval/configs/fit_image.yaml` is four lines and the dry-run expands it to
  epochs, folds, sample sizes, and optimizer. This is a real mitigation for "defaults
  hidden in code" and it should be advertised in the README, which currently only says a
  dry-run "prints root-qualified strings".
- The typed loader rejects unknown keys and missing keys (`geodive/config.py:140-152`)
  and duplicate YAML keys (`geodive/config.py:25-39`). Typos fail loudly.
- `geodive/cache/runner.py:47-54` carries an explicit docstring saying any dataset name
  other than `smoke` is your own directory. That is the single clearest BYO signal in
  the tree, and it is buried in a private function.
- README.md:50-56 already states the BYO contract in prose ("evaluating your own tiles
  means placing them in a sibling directory..."), and the tile-id rule `zoom_x_y` with
  parent `(z-1)_(x>>1)_(y>>1)` is stated at README.md:58. Someone wrote this with a
  BYO reader in mind. The gaps below are about what that paragraph leaves out.

---

## Findings

### 1. Query sampling and eligibility are unreachable from any config file
**Severity: blocker**

`build_dense20k_evalset` defaults `num_queries=5000`, `seed=42`, `min_pixel_area=300`,
`gallery_size=None` (`geodive/data/evalset.py:186-191`). `_evalset`
(`geodive/cache/runner.py:61-66`) passes only `crop_padding`, `min_pad_px`, and `name`;
`CacheConfig` (`geodive/cache_config.py:36-46`) and `CACHE_DEFAULTS`
(`geodive/cache_config.py:11-16`) have no fields for the other four.

Consequence for me: I point `dataset:` at my 40,000-object corpus and get a silent
sample of 5,000 queries drawn with seed 42, with every object under 300 px² dropped
first (`geodive/data/evalset.py:139-140`). Nothing in the YAML, the dry-run plan, or the
cache metadata says this happened — `n_queries` in the cache JSON just reads 5000 and
looks like my number. This is the single worst item on the list because it is invisible
in *both* directions: the config does not offer the knob and the artifact does not
confess the value.

*Fix:* add `queries: {count, seed, min_pixel_area, gallery_size}` to `CacheConfig` /
`CACHE_DEFAULTS` and thread it through `_evalset`.

### 2. Tile side length is hardcoded to 256 px inside the size fraction
**Severity: blocker**

`geodive/data/evalset.py:162` computes `size_frac` as
`pixel_area_at_anchor / (256.0 * 256.0)`. There is no tile-size config key anywhere and
no check that the imagery is 256 px.

If my tiles are 512 px, every `size_frac` is 4x too small. That silently corrupts (a) the
`<1% / 1-2% / 2-5% / >=5%` strata in `POLICY_SIZE_BUCKETS`
(`geodive/metrics.py:68-77`), which is the paper's headline breakdown and would be mine
too, and (b) the `logn`/size feature the `sizeaware` head is fit on
(`geodive/bounds/registry.py:99-104`). The numbers still come out; they are just wrong,
and `clamp=True` on the bucket spec means nothing lands out of range to tip me off.

*Fix:* read the tile side from the first imagery row (or add `tile_px` to the cache
recipe), divide by it, and record it in cache metadata.

### 3. Category rollups collapse to "other" with no warning
**Severity: confusing**

`_inverse_vocab` returns `{}` when `instances/tag_vocab.pt` is absent
(`geodive/data/evalset.py:99-101`), and `_category` then labels every query `"other"`
(`geodive/data/evalset.py:110-120`). `_evalset` always passes the path
(`geodive/cache/runner.py:63`), so absence is the normal BYO case. Worse, `TIER1_KEYS`
(`geodive/data/evalset.py:17-22`) is a fixed 22-entry OSM key whitelist — `building`,
`amenity`, `waterway`, `aeroway`... — so even if I *do* supply a vocabulary in the right
`(key, value) -> index` shape, my non-OSM keys all fall through to `"other"` at
`evalset.py:120`.

The cache is written, validated, and carries a `categories` list of 5,000 identical
strings. Every per-category rollup downstream is then a single degenerate row.

*Fix:* record `categories_source` in cache metadata, and warn (or fail on an explicit
flag) when the vocabulary is missing or yields zero Tier-1 hits.

### 4. A flat, single-zoom gallery produces a structurally empty cache that still validates
**Severity: blocker**

This is the most likely first mistake for a BYO user: bring a set of tiles at one zoom
level and expect the tool to build the pyramid. It does not — `PyramidTree`
(`geodive/tree.py:123-141`) only links parents that are *present in the node set*.

With no present parents, `object_ancestor_gaps` (`geodive/bounds/targets.py:101-136`)
appends nothing and returns five zero-length arrays. `_validate_shapes`
(`geodive/cache/schema.py:109-130`) is satisfied — the gap arrays are 1-D and equal, and
`n_gap_rows: 0` matches — so `build_image_cache` writes and validates a cache that
cannot support a single bound. The failure surfaces two stages later, either as a
degenerate fit (`padded_members` finds no internal nodes,
`geodive/bounds/targets.py:29-32`) or as
`percent: expected at least root floor 100.000000, got 5.0` from
`budget_fraction_to_cap` (`geodive/costs.py:42-44`), because every node is its own root.
Neither message mentions missing parent tiles.

*Fix:* fail in `build_image_cache` when `n_gap_rows == 0` or `n_roots == n_nodes`, with
a message naming absent parent tiles as the cause.

### 5. No stated source for the encoder, which every path needs
**Severity: blocker**

`eval/configs/cache_image.yaml:9` and `cache_patches.yaml:9` name
`released/cropmid_final.sanitized.ckpt`. README.md:48 calls it "The released adapter"
but no file in the tree gives a URL, a hash, or a hosting location, and
`grep -ri download` over the docs returns only PyTorch wheel indexes. The only
alternative — `train/config.yaml` — requires Git-10M-shaped inputs, so "just train your
own" is not a path a BYO user can take first.

Compounding it: `train/config.yaml:34` names backbone `dinov3_sat_vitl16`, which
`_build_checkpoint_backbone` fetches via
`AutoConfig.from_pretrained(spec.model_name, trust_remote_code=True)`
(`geodive/adapter/encoders.py:100-104`). Nothing mentions gated access or a token;
`envs/geodive.env.example:4` sets `HF_HOME` but not `HF_TOKEN`.

*Fix:* add a "Getting the encoder" README section with the download location and
checksum, plus the Hugging Face access note for the backbone.

### 6. `cache:` — the one key that repoints everything at my data — is absent from the shipped configs
**Severity: confusing**

`eval/configs/descent_router.yaml` and `eval/configs/fit_image.yaml` contain no `cache`
key at all. The value arrives from `DESCENT_DEFAULTS["cache"] = "results:caches/image"`
(`geodive/descent_config.py:23`) and `FIT_DEFAULTS["cache"]`
(`geodive/fit_config.py:14`). I copy `descent_router.yaml`, scan it for anything naming a
dataset, find nothing, and conclude it is dataset-agnostic — when in fact it is silently
bound to one hardcoded stem. (`descent_smoke.yaml:17` and `rerank_canonical.yaml:25` do
write it out, which makes the omission in the two paper configs read as an oversight
rather than a convention.)

*Fix:* write `cache:` explicitly in every shipped descent, fit, rerank, and compare
config, even where it equals the default.

### 7. `--seed` does not reseed the evaluation set
**Severity: confusing**

`run_seed` (`geodive/config.py:53`, overridable via `--seed`,
`geodive/script.py:22`) reaches the evalset only on the smoke branch
(`geodive/cache/runner.py:56`). The real branch never passes it, so query sampling stays
on the literal `seed=42` from finding 1. Re-running with `--seed 7` produces a
byte-identical query set while the resolved config and the summary both record seed 7.

*Fix:* pass `config.run_seed` into `build_dense20k_evalset`.

### 8. The descent summary records a dataset name that is not the dataset
**Severity: confusing**

`geodive/descent_runner.py:42` sets `"dataset": config.preset.split(".", 1)[0]`. For
`descent_router.yaml` (`preset: image.router_all_arms`) that is the literal string
`"image"`, for `rerank_canonical.yaml` it would be `"paper"`. The cache's actual
`dataset` field — which *is* my directory name, written at
`geodive/cache/image.py:119` and identity-checked on resume at
`geodive/cache/image.py:180-193` — never reaches the summary. So the cache layer
enforces dataset identity carefully and the summary layer then labels the run with an
unrelated token.

*Fix:* take `dataset` from `data.metadata["dataset"]`.

### 9. `cosine_top_200` is a literal label decoupled from the shortlist depth
**Severity: confusing**

`geodive/rerank.py:378-381` keys the universe on the literal string `cosine_top_200`
while the actual depth comes from `config.shortlist`
(`geodive/rerank_config.py:12` default 200). `eval/configs/rerank_smoke.yaml:16` sets
`shortlist: 8` and still emits a result column called `cosine_top_200`. A BYO user
tuning the shortlist for a small gallery will publish mislabeled numbers.

*Fix:* rename the universe `cosine_shortlist` and record the depth in output metadata.

### 10. Training's `parent` target mode has an undocumented hardcoded zoom floor
**Severity: confusing**

`_active_ids` applies `mask &= zoom > 10` when `target_mode == "parent"`
(`geodive/data/instances.py:122-123`), sitting directly beside the *configurable*
`min_anchor_zoom` / `max_anchor_zoom` (`train/config.yaml:13,17`). A local pyramid
numbered 0-6 masks to nothing and raises
`instances.train: expected at least one active row, got empty`
(`geodive/data/instances.py:137`). The message is clear about the symptom and gives no
hint that a literal `10` is the cause, and the two neighbouring keys I *can* set look
like the obvious culprits.

*Fix:* derive the floor from `min_anchor_zoom`, or expose it as `parent_min_zoom`.

### 11. The input format contract is not written down anywhere
**Severity: blocker** (this is the direct answer to "is it in one place?" — no)

README.md:42-47 names the six files but not one array, key, dtype, or container shape.
The real contract lives only in the loaders:

- `inst_metadata.npz` must carry `pixel_area_at_anchor`, `anchor_zoom`, `anchor_x`,
  `anchor_y`, `bbox_px` as `[N,4]`, aligned (`geodive/data/instances.py:101-112`), plus
  optional `tag_ids` / `tag_ids_ptr` as a CSR-style pair
  (`geodive/data/evalset.py:123-130`, `evalset.py:116`). `bbox_px` is `xmin,ymin,xmax,ymax`
  in anchor-tile pixels — inferable only from `evalset.py:158` and `crops.py:46`.
- `location_to_indices.pkl` must be a pickled mapping to *exactly one* row per tile,
  optionally wrapped as `{"format": "git10m_location_to_indices_v1",
  "location_to_indices": {...}}` (`geodive/data/instances.py:54-72`).
- `spatial_split.json` must be a mapping whose `spatial_split_key`
  (`train/config.yaml:20`, value `train_caption_ids`) names a list of instance-row
  indices in `[0, N)` (`geodive/data/instances.py:88-98`).
- `tag_vocab.pt` must be a mapping `(key, value) -> index`, inverted at
  `geodive/data/evalset.py:107`.
- `imagery` must be a `save_to_disk` dataset with `location`, `site_id`, `image`
  (`geodive/data/evalset.py:198`), where `location` is the canonical `z_x_y` string
  validated at `geodive/tree.py:105-112`.

Each loader's error message is genuinely good — `_spatial_mask` even prints the
available keys (`instances.py:92`), and `_read_metadata` lists exactly which arrays are
missing. But there is no document to build against; you discover the schema by running
into six errors in sequence, and one of them (`tag_vocab`) does not error at all
(finding 3).

*Fix:* add a "Dataset contract" section to the README (or a `docs/DATA_CONTRACT.md`
linked from it) with every array, dtype, index convention, and container shape in one
table.

### 12. `site_id` is load-bearing and undefined, and "site" means two different things
**Severity: confusing**

`build_dense20k_evalset` groups the gallery by the imagery `site_id` column and admits
only *complete* sites containing a query target
(`geodive/data/evalset.py:198-209`, `_gallery_ids` at `evalset.py:168-183`). So my
gallery size is a consequence of how I assign `site_id`, and the README says only
"Evaluation rows with `location`, `site_id`, and `image` columns" (README.md:45). If I
give every tile a unique `site_id` I get one gallery; if I give them all the same one I
get another; nothing tells me which I want.

Separately, descent's cross-validation blocks on "site" meaning the *quadtree root*
(`node_root_index`, `geodive/protocol.py:81-101`, used by `site_kfold` at
`protocol.py:123-158`), which is unrelated to the imagery column. Two concepts, one word,
and the fold logic silently depends on my tree having at least `k=3` roots
(`protocol.py:139-140`, which does at least error clearly).

*Fix:* define `site_id` in the README as the tile-group key that determines gallery
composition, and rename the fold concept `root_block`.

### 13. The data-manifest stage hardcodes the paper's two dataset names into its schema
**Severity: confusing**

`DatasetRefs` (`geodive/train_config.py:13-20`) makes `git10m_id`, `git10m_revision`,
`dense20k_id`, `dense20k_revision` *required* keys, and `geodive/data/runner.py:15-23`
rejects any of them empty. To run stage 1 on my own data I must invent four values for
datasets I am not using; the emitted manifest then labels them `git10m` and `dense20k`
(`geodive/data/runner.py:38-39`). `eval/configs/data_smoke.yaml:5-8` shows the authors
hitting this themselves and filling in `local-smoke` / `fixture`.

*Fix:* replace with a free-form `sources: {name: {id, revision}}` mapping.

### 14. Every comparison preset is a closed, paper-named registry
**Severity: polish**

`_REQUIRED` and `_ARM_NAMES` (`geodive/compare_config.py:24-58`) admit only 17 fixed
names — `baselines.paper`, `otm.image_fullgrid`, `rl_pointer.text_s74`,
`zoomeye.llava_caption_first_tiles4`. Unregistered names fail cleanly
(`compare_config.py:153-154`).

This is less broken than it looks: the preset selects a *parameter schema*, and every
parameter including `cache` is in the YAML (confirmed by dry-running
`compare_otm.yaml`), so a BYO run works by keeping the paper preset name and repointing
`cache`. But nothing says so, and `.paper` in the name reads as "this is the paper's
data", which is precisely the wrong inference.

*Fix:* rename by mechanism (`otm.fullgrid`) and state in `eval/README.md` that a preset
names a parameter schema, not a dataset.

### 15. `profile` conflates "synthetic fixture" with "the paper"
**Severity: polish**

`load_train_config` admits only `paper|smoke|heldout_overlap`
(`geodive/train_config.py:142-145`), and the only behavioral branch is smoke-vs-real
(`geodive/adapter/runner.py:24-25` swaps backbone and dim, `runner.py:50-51` swaps the
datamodule). Training on my own imagery means writing `profile: paper`, which is
actively misleading in a resolved-config artifact.

*Fix:* rename to `data_source: synthetic | instances`.

### 16. The cluster surface is genuinely site-neutral — with four small gaps
**Severity: polish**

Credit first: `launch/geodive.sbatch`, `setup.sbatch`, and `zoomeye.sbatch` name no
account, no partition, no `module load`, and no absolute path;
`launch/README.md:21-41` explains `SBATCH_ACCOUNT` / `SBATCH_PARTITION` and the
`sbatch --test-only` placement check, including the specific failure mode of landing on
a CPU default partition. `launch/submit.sh` validates before printing. This is better
than most released repos.

Remaining gaps:
- `launch/geodive.sbatch:13` never exports or sources the three roots; it relies on
  Slurm's default environment propagation from the submitting shell. Undocumented.
- `envs/geodive.env.example` is referenced once (README.md:26) and sourced by nothing.
- `VLLM_API_KEY` (`geodive/compare_config.py:175`) is undocumented and absent from the
  example file.
- `GEODIVE_REFERENCE_ROOT` appears in a pytest marker description
  (`pyproject.toml:60`) but is read nowhere in the tree — a stale reference to the
  authors' setup.

*Fix:* source `envs/geodive.env` from the sbatch scripts, add the two live variables to
the example, drop the dead one.

### 17. The ZoomEye launcher pins localhost port 8000
**Severity: polish**

`launch/zoomeye.sbatch:48,53,57` hardcode `--port 8000` and `http://127.0.0.1:8000`.
Two of these jobs landing on one node collide.

*Fix:* derive the port from `SLURM_JOB_ID` and pass it to both server and client.

### 18. Nothing in the directory listing points at the BYO path
**Severity: confusing** (this is the answer to question 5)

Top level is `eval/ train/ paper/ launch/ envs/ geodive/`. Two of the six are
paper-and-cluster infrastructure; `geodive/` is the library. There is no `data/`,
`datasets/`, `examples/`, or `templates/`. Inside `eval/configs/`, 55 files sit flat with
smoke, paper, and text recipes interleaved and paper-specific names
(`text_descent_gallery_s74.yaml`, `descent_tdm_paper.yaml`, `rerank_canonical.yaml`)
adjacent to the generic ones, so I cannot tell by name which file is a template and which
encodes a paper decision. The one file that *is* a usable starting point —
`cache_smoke.yaml`, eight lines — is named after a test.

**Concretely, what I would rename / merge / split:**
- Split `eval/configs/` into `eval/configs/{smoke,paper,template}/`; `template/` holds
  one commented copy of each stage with every key written out (no reliance on the
  `*_DEFAULTS` dicts).
- Add a top-level `datasets/` with `datasets/README.md` (the finding-11 contract),
  `datasets/example/` as a tiny 3-level skeleton, and a `datasets/build_example.py` that
  writes it so the whole cache -> fit -> descent chain is runnable on synthetic-but-real-
  shaped data.
- Rename `geodive/data/evalset.py`'s `Dense20KEvalSet` -> `TileEvalSet`,
  `build_dense20k_evalset` -> `build_evalset`, `load_dense20k_imagery` ->
  `load_tile_imagery`, and `Git10MInstanceDataset` -> `InstanceCropDataset`. These names
  appear in 20+ call sites and are the strongest signal in the code that the loaders are
  dataset-specific when they are, in fact, generic.
- Merge `geodive/cache_config.py`'s dataset validation and the `_evalset` docstring into
  one documented `DatasetSpec` so the BYO contract has a single home in code as well as
  in docs.

### 19. Only an import is tested
**Severity: polish**

`tests/test_smoke.py` is seven lines asserting `geodive.__name__ == "geodive"`. Nothing
exercises the data contract, so every finding above is untested and would regress
silently.

*Fix:* add a fixture test that writes a minimal three-level BYO dataset into a temp data
root and runs cache -> fit -> descent end to end on CPU.

---

## Verdict on the four questions

1. **What must I put where, and is it in one place?** The *files* are in one place
   (README.md:40-58, and it is a good table). The *formats* are in no place — six
   loaders hold the real schema (finding 11). The tile-id and parent rules are stated,
   which is the hardest part to reverse-engineer, so the gap is narrower than it could
   be.
2. **Which configs, which keys, are defaults visible?** Copy `cache_image.yaml`,
   `fit_image.yaml`, `descent_router.yaml`, `rerank_canonical.yaml`. Change `dataset`,
   `encoder`, `output`, and `cache` — the last of which is not written in two of the four
   (finding 6). Keys are well named. Defaults are in Python dicts, not YAML, but
   `--dry-run` renders them, which is an acceptable trade the docs undersell. The
   exception is finding 1, where four decisive parameters exist in *neither* place.
3. **What breaks on non-paper data, loudly or silently?** Loudly and well: missing npz
   arrays, non-canonical tile ids, mismatched cache identity on resume, unregistered
   compare presets, too few sites for k folds. Silently: query subsampling and the
   300 px² floor (1), the 256 px tile assumption (2), all-`other` categories (3), an
   empty-but-valid cache from a flat gallery (4), a mislabeled dataset in the summary
   (8), a mislabeled shortlist column (9), and an ignored `--seed` (7). The silent set is
   concentrated in exactly one file, `geodive/data/evalset.py`, which is the good news.
4. **Where does the environment assume the authors' cluster?** Barely anywhere
   (finding 16). Three env vars, no site values in the sbatch files, an explicit note
   about setting your own account and partition. The real coupling is not the cluster —
   it is the unobtainable encoder checkpoint (finding 5).

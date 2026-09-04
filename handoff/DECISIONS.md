# Orchestrator rulings for the lean GeoDIVE repo (inputs to synthesis)

These are the calls I am making on the owner's behalf so the accounting converges. Each is
reversible; items marked ASK are surfaced to the owner with a recommendation.

## Scope of the lean repo
1. The lean repo reproduces exactly the submitted assets listed in CONTEXT.md (main + supp) from
   raw data, plus nothing else. Anything on the "not in paper" list is removed from the lean
   branch. The current tree is preserved verbatim under an annotated tag
   (`archive/geodive-submission-2026-09-01`) on the existing branch; nothing is lost.
2. Build on a NEW branch in a NEW worktree; never rewrite `geodive` in place.
3. Provenance archives (`analysis/`, `final_results_tables/`, `docs/paper*`, `docs/results*`,
   `paper/` mirror + ledgers, `figures/{src,out,assets,data(except B1 inputs),paste_ready,
   powerpoint,dev/A*,B2-B5,C*,F8,aug_*}`, `local_scratch`, `results_pull` tracked bits) are
   ARCHIVE: reachable through the tag, absent from the lean tree.

## Package and environment
4. `src/` becomes an installable package `geodive/` (`[tool.uv] package = true`, hatchling),
   with `[project.scripts] geodive = "geodive.cli:main"`. This removes every `PYTHONPATH`
   export and `sys.path.insert`. (ASK only on the name; recommendation: `geodive`.)
5. uv is the only environment surface: `uv sync --locked [--extra ...]` once per machine,
   `uv run --locked --no-sync geodive <stage> --config <yaml>` in every launcher. No
   `.venv/bin/python`, no `source .venv/bin/activate`, no `uv pip`. `requirements.txt`
   deleted. `required-version = ">=0.11"`. Python pinned `==3.11.*`.
6. pyproject: core deps only (torch, torchvision, lightning, numpy<2, pillow, tqdm, pyyaml,
   datasets, pyarrow<15, pandas, scipy, transformers, huggingface-hub); extras `train`
   (wandb), `encoders` (open-clip), `text` (open-clip + text lane), `zoomeye` (aiohttp
   client), `figures` (matplotlib), `systems` (faiss-cpu); dev group (pytest). `timm`,
   `segearth`, `data-pipeline` groups deleted.
7. ZoomEye's vLLM server is a second locked uv project at `envs/zoomeye/` (own pyproject +
   uv.lock + the 12-line py3.11 shim tracked). No other sidecar envs survive.
8. One env template `envs/geodive.env.example` with a single required root
   (`GEODIVE_DATA_ROOT`) plus optional `GEODIVE_CKPT_ROOT`, `GEODIVE_RESULTS_ROOT`, `HF_HOME`,
   `WANDB_MODE`; every other path is `${GEODIVE_DATA_ROOT}/...` inside tracked configs.
   Silent machine-path fallbacks are removed.

## Code structure (guiding rules; the architects propose the concrete tree)
9. One traversal implementation, with the exact-cap prefix semantics that produced every paper
   number (`bestfirst_order`). The four mechanism strategies (beam, greedy path, attention
   sampling, level-sync top-K, ZoomSearch schedule) are built on the same core. hrun /
   eval_hierarchical / HierarchyIndex go.
10. One head registry (arm name -> head class, loss, features, seed label), one fit loop with
    pluggable loss (pinball / L2 / trapezoid / beta-NLL for the variance head), one scorer
    contract returning (priority, cosine) matrices, one fold protocol module, one records
    schema + writer, one paired site-bootstrap report. Legacy arm labels are kept as aliases
    with explicit seed labels so fitted heads replay.
11. The four descent CLIs (distributional_descent, cv_descent, cv_adaptive, budget_sweep)
    collapse into one config-driven runner with fixed-budget and adaptive-stop modes plus an
    optional MaxSim rerank step; the unified launchers become named YAML configs. Comparison
    arms (OTM, VAS, RL pointer BC + pointwise control, ZoomEye system, TDM head, cascade,
    ANN timing, subsample / coarse-level controls) are stages of the same CLI reading the
    same cache, with their flag walls turned into configs. REINFORCE is cut.
12. Tables: one generator that emits each submitted `.tex` verbatim from the artifact bundle
    (diff-tested against the submitted files). Figures: one package, one script per figure,
    shared style, artifact paths from config. Static author figures (M-F1, M-F2, the M-F4
    composite, S-F2) live in `figures/static/` with their source PNG/pptx.
13. A small committed artifact bundle (`paper_artifacts/`, JSON/CSV only, the exact files the
    renderers and table generator read; records `.npz` excluded unless < 5 MB each) plus a
    manifest mapping asset -> artifact -> stage -> config. Large caches/records stay external
    and are documented with sizes and checksums.
14. Numbers gate: after the rebuild, regenerate the unified bundle on TGI with the lean code and
    compare to the submitted artifacts (rank-exact where the fit is deterministic; bounded FP
    tolerance otherwise; every table cell must match at display precision). Consolidations that
    change the RNG stream are allowed only if this gate passes; otherwise the legacy call order
    is preserved.
15. Style: the house style from the AI-ism audit (section C) is binding: one-sentence module
    docstrings, no history/dates/job ids/rulings/agents/paper cells in code or configs, no
    sha attestation or overwrite guards in launchers, ≤7 CLI overrides per command, one
    atomic writer, result envelope ≤12 top-level keys.

## Text lane
16. Port Dan's minimal producer set (build_text_bound_cache, subset_bound_cache,
    train_text_tile_git10m_qkvo + openclip_lora, georsclip_ft / siglip2 encoder cards,
    render_caption_example, and the caption_v8 captioner with prompt_v8 + crop util) as
    stages of the same CLI (`text` extra). The rlp_text aggregation gets a real script. The
    corpus regeneration (InternVL3-38B via lmdeploy) is documented as an optional heavy stage;
    the caption parquets are treated as data assets. ASK: confirm importing Dan's untracked
    code into the shared repo (same paper, same lab) and whether he wants to own that port.

## Training options (owner ask)
17. Training config gains `loss.bound: {enabled: false, kind: pinball|trapezoid, quantile: 0.99}`
    which trains a size-aware residual head (query, tile, log n) jointly with the adapter
    against the descendant-max target already computed as S* (image mode); the trapezoid code
    path is the existing one, pinball replaces its validity/tightness pair. Default off (the
    paper adapter uses one-way InfoNCE only).
18. `model.query_encoder: shared | separate` where `separate` = an independent LoRA adapter set
    on the same frozen backbone for query crops (the cheap, sensible variant); the existing
    `use_dual_encoder` (a second full VisionEncoder) is dropped. ASK if a full second backbone
    is wanted instead.

## Items decided as CUT despite one loose paper reference (ASK, recommendation given)
19. Perturbation eval (one supp sentence: "changes reach at 25% by at most 2 points"):
    recommend CUT; the sentence is backed by the archived artifact and the tag.
20. `lift_vs_n.py` (figure retired), `fig4_pack` (uncited), `giant_table`, `pareto_manifest`,
    `flagship_paired_ci`, `bound_violation_stats`, `export_bound_mats`, `small_adds`,
    `latency_hardening`, `decision_strip`, `eval_manifest_anchor`, `preflight` variants: CUT.
21. `src/data_pipeline` (OSM/buildings ingestion that built the HF datasets): ARCHIVE; the lean
    repo documents the HF datasets and schemas instead. (The captioner is ported per #16.)

## Provenance facts to surface to the owner (camera-ready, not code)
22. Supp tab:mechanisms greedy / attention / ZoomSearch rows come from the OLD adapter cache
    bundle (size-aware reference 83.26 vs 89.90 elsewhere); level-sync and beam rows are v3.
23. Fig 3 image-panel BC curve uses the freeze-era 49.07 basis; Table 3 / tab:policies use the
    nine-cell 49.91 basis.
24. Text lane: 4,522 queries not 4,000; caption crops padded 0.30 not 0.15; LoRA recipe
    details (alpha 32, q/k/v/o + MLP, 8 epochs, bs 48, lr 2e-4, best-val selection) omitted.
25. 2.179 ms/forward and 125.68 GFLOPs have no measurement artifact; 2.142 / 2.162 ms exist.
26. Producers that exist nowhere: size_stratified_policy.json (Table 3 buckets),
    policies_paired_vs_unified_ref.json, ninecell_summary.json, the ZoomEye completion/expansion
    harmonizer, the 2.8 h latency median, rlp_text aggregation, the M-F4 composite. The lean
    repo must re-implement these as real stages and regenerate the artifacts.
27. The a15 LoRA base config (`dinov3_sat_i2i_stageA_lora_b.yaml`) exists only in the old TGI
    tree `/projects/bdbk/hiqbal/boundeo`; copy it before that tree is deleted.
28. `scripts/baseline_tdm.py` working copy (uncommitted, both trees) is the version that produced
    the TDM row; commit it.

## Rulings on the ASK items raised by the file-level slices (2026-09-02)
29. Perturbation suite: CUT (ruling 19 stands). The supp sentence is a camera-ready item.
30. LICENSE says Apache-2.0, README says MIT: keep the LICENSE file as the legal source and fix the
    README; surface to the owner in case MIT was intended.
31. The a15 LoRA base config was recovered from the old TGI tree (scratchpad tgi_only/boundeo/...);
    the lean tree gets ONE self-contained training config (fully resolved recipe: frozen backbone,
    LoRA r16/a32/d0.05 on q,k,v,o,up,down; batch 96 x 2; crop 0.15/4; AdamW 1e-4; 20 epochs) plus
    a smoke variant. `loss.compose_target` and any other old-tree base.yaml keys are reconciled
    explicitly at build time. The real U-1 launcher is run_cropmid_retrain_hiqbal.sbatch (old TGI
    root), not scripts/sbatch_cropmid_lora.sbatch.
32. M-F4 (qualitative figure): the reproduction boundary is the qualitative export stage (TGI
    export_*.py + QUAL_BROWSE build scripts, ported as one stage) producing the per-case panels;
    the five-example composite is rebuilt as a real renderer so the figure is regenerable.
    Numbers/panels may differ cosmetically from the hand composite. ASK the owner to confirm.
33. M-F3 image-panel BC curve: regenerate on the nine-cell v4 basis so the figure agrees with
    Table 3 (camera-ready change; flag). policy_table.py is replaced by a small stage that
    pools the nine cells.
34. S-T3 encoder rows: regenerate all six rows on the lean code from the frozen/other-encoder
    caches (the exact old CV invocation is unrecorded; values may move within seed noise).
35. Learned-stopping sentence (2.0-3.7%): producer is Dan's stopping_gbdt run on the retired
    cache; CUT the code; camera-ready note.
36. VAS: the exact producer is git blob bb008ef7:scripts/vas_policy/run_vas.py (preserved in
    scratchpad); the lean VAS stage is built from that blob, not from the drifted HEAD copy;
    policy_fullgrid_finalize and the native-timing wrappers become part of the stage.
37. Beam rows (S-T9): the producer is baseline_beam.py at 7fea477 driven by the scratch wrapper
    w2_adopt_beam_capture_r2.py (both preserved); fold into the mechanisms stage.
38. Missing aggregators (size-stratified table, policies paired deltas, nine-cell summary, ZoomEye
    completion/expansion harmonizers, 2.8 h latency median, rlp_text pooling): re-implemented as
    small report stages that read records; their outputs replace the orphan artifacts.
39. zoomeye_system/driver.py: split so the live surface (LLaVA-OV-7B / Qwen3-VL-8B,
    caption_first, tiles4, vLLM client) is isolated; Moondream, direct_two_image, native9,
    skiplevel, deepstart, DeepEyes-shared code paths are CUT.
40. train.py: the osm_o2i branch, pickle aliases and hierarchy-index plumbing go in the same
    change that deletes src/osm_dataset.py, src/rasterize.py, src/hierarchy_index.py.
41. Checkpoint compatibility: before slimming the Lightning/model constructors, add a test that
    loads cropmid_final.sanitized.ckpt hyper_parameters through the slim surface (or the sanitize
    step maps old keys), so the released checkpoint keeps loading.
42. paper_artifacts/ = renderer/table inputs only; a separate PROVENANCE manifest lists the
    artifact + field behind every prose number (S-P1..S-P6).
43. lift_vs_n (B9) is dropped from the run surface with the script.
44. Refresh inventory.tsv immediately before executing the cleanup (nine docs files and a few
    untracked build products postdate the snapshot).
45. Training-code lineage: the deployed adapter (job 157274) was trained by the OLD TGI tree
    /projects/bdbk/hiqbal/boundeo @ acfcac5 (copies of its train.py, src/{global_inst_dataset,
    lightning_module, encoder, boundclip, config, lora}.py and config chain are preserved in
    scratchpad tgi_only/boundeo/). Local (branch geodive) descends from Dan's snapshot and
    differs in six of those files (old tree adds compose_target/mean_loo, a support-pool
    auxiliary loss, query-view augmentation, memmapped masks; local hard-codes the global
    target and always masks duplicate-anchor negatives). For the deployed config
    (compose_target=global, support_pool_weight=0, query_view_aug off, bounds.mode=none,
    i2i InfoNCE only, duplicate mask on) the two forward/loss paths are the same computation.
    The lean training path is built from the LOCAL lineage; equivalence is documented by the
    resolved recipe (results_pull/seed_variance/resolved_training_recipe.json) plus a diff
    review, and the released checkpoint is loaded through the slim constructor (ruling 41).
    A full from-scratch retrain with the lean code (~7 h A100) is offered as an optional gate;
    ASK whether to run it.

## Rulings on the function-level ASK items (2026-09-02, after the codex slices)
46. Traversal home: ONE module. Today's `src/eval/hsearch.py` semantics (exact-cap prefix order,
    adaptive margin stop, per-level beam, greedy path, attention sampling, level-sync top-K,
    ZoomSearch schedule) live in the lean package's search module; `src/bounds/traversal.py`
    is NOT created. `scripts/descent_recall_maxsim.py` and `rungs.best_first_order` go.
47. Shared timing helpers live in a neutral module (the lean package's `timing.py`), not in a
    policy-specific one.
48. ZoomEye: the two-engine (LLaVA-OV-7B, Qwen3-VL-8B) caption-first / tiles4 surface is the
    only maintained surface; `logprob_token_ids` is the sole scoring transport; one canonical
    launcher per engine owns the vLLM flags; visit rows reduce to {query, step, tile,
    existence}; the S-T7 analyzer becomes the single producer of the combined-50 table and the
    2.8 h latency statistic; the attrition/permutation block is dropped.
49. RL pointer: REINFORCE is deleted after moving the deterministic rollout/evaluation
    helpers; one tracked summarizer reproduces the nine-cell aggregate, the size-stratified
    table, and the paired-vs-reference deltas; the persisted-cell checkpoint stays as one
    compact atomic file.
50. OTM: one producer with presets {image_fullgrid, image_sizeaware_control, text_s74}; the
    timed variant is a flag on the same producer with identity validation, not a second copy;
    `decision_strip.py` is cut.
51. VAS: the bb008ef7 reduced-spec producer becomes the `paper_fullgrid` preset in ordinary
    source (no git-show/exec loading); v4_s2 code and its selector are cut; native timing is a
    flag.
52. `policy_table.py` becomes a two-mode producer (figure overlay from the nine-cell basis per
    ruling 33; supplement rows + paired JSON), and the fidelity-finalizer logic moves into the
    OTM/VAS producers without commit/SHA/walltime metadata.
53. Tables: one generator with five emitters (M-T1 joint, M-T2, S-T3, S-T4, S-T5) reading a
    checksum-pinned bundle manifest; byte-compared against the frozen tex. S-T4 and S-T3 are
    regenerated on the unified surface (rulings 34 and the numbers gate decide whether cells
    move). `merge_lora_checkpoint.py` + `sanitize_ckpt_hparams.py` become one
    `export-checkpoint` stage; the released `cropmid_final.sanitized.ckpt` contract is kept.
54. Figures: `figures/paper/{style,corpus_map,pareto_pair,qualitative_traversal,rerank_frontier,
    money_traversal,order_stats}.py` driven by one figures config; D10's synthetic experiment
    moves next to the mechanism probes and emits the S-T10 rows; the qualitative chain is
    `qualitative/{mine,export_cases}` feeding both M-F4 and S-F4 renderers (ruling 32).
55. Systems: `latency_measurement.py` keeps the paper preset only (cascade and 44-query ZoomEye
    branches cut); `exhaustive_maxsim.py` becomes a thin runner over a shared MaxSim module;
    `leave64_ancestor_overlap_sensitivity.py` is replaced by a ~120-line comparator over the
    matched canonical-replay and held-out-retrain records (the experiment the paper sentence
    actually describes); `latency_hardening.py` cut.
56. Camera-ready flags added from these slices: cascade TFLOPs column applies a latency ratio
    (0.208) where the FLOP ratio (~0.137) belongs (551 vs ~367 TFLOPs); M-T2 exhaustive+MaxSim
    row is the cosine-top-200 variant (86.38/97.30/98.88) while full MaxSim is
    86.38/97.24/98.84; beam-64 exhausts at 5.65% so its 10% and 25% timing cells repeat;
    "64 and their quadtree neighbours removed" should read "the 64 ancestor-overlapping
    training objects removed".
57. Tests: keep the environment smoke, the fold/bootstrap protocol suite, and one semantic
    test per surviving contract (tree arithmetic, exact-cap traversal + strategies, head
    fitting repeatability, cache build, query crop, records, tables byte-diff); everything
    tied to cut arms goes; the checkpoint-compatibility test of ruling 41 is added.

## Rulings triggered by the 38 hostile-verifier reports (2026-09-02, results/verify/*.json)
58. Amend ruling 20: `scripts/export_bound_mats.py` is KEPT (folded into the mechanisms stage); the
    S-T9 non-beam rows read the size-aware sidecar bound matrices it writes. `fig4_pack` stays
    CUT; `results/crop_v3/fig4_tdm_budgets.json` survives only on the archive tag.
59. `src/data_pipeline/utils.py` live members (crop_with_padding, summarize_tags/keep_tag_pair,
    smod_label_from_hist, wc_summary_from_hist, setup_logger, the SMOD/TILE/TIER constants)
    MOVE into the ported caption stage's helper module (rulings 16, 21); the rest is archived.
60. `scripts/preflight_mao_matrix.py` is CUT; the config validation the adapter launcher needs
    becomes part of the train stage (`geodive train --check`), and the launcher line that
    invokes the preflight goes in the same change.
61. `scripts/value_targets/`: only `diagnose_sampled_target_bias.py` survives, as a standalone
    probe stage (the __init__/run_value_targets import edge the removed-arms slice cited does
    not exist); asset_map's closure entries for those two files are wrong.
62. Test carve-outs from the blanket checks/** keep: `test_hier_smoke`, `test_bound_analysis_smoke`,
    `test_hierarchy_integration`, `test_text_encoder_sources`, `test_value_targets` (except the
    sampled-target-bias case), `test_vas_s1_selector`, `test_fig4_pack`, `test_small_adds`,
    `test_giant_table_upgrade`, `test_build_split_files` are CUT with their modules;
    `test_stratified_tables` keeps its S-T4 assertions minus the giant-table import;
    `test_bound_models`/`test_bound_checkpoint` keep the M1c + head save/load cases;
    `test_fake_data` is rewritten (Git10M instance sample + location-index guard only).
63. README.md, CLAUDE.md, LICENSE: the lean tree gets new README/CLAUDE files written from
    scratch; LICENSE kept (ruling 30).
64. Reference binaries: the byte-matched submitted PDFs produced by the surviving renderers
    (pareto_pair, rerank_frontier, money_traversal, order_stats, corpus_map v3) are kept as
    regression references in `paper_artifacts/reference_figures/` so the figure stage can be
    diffed against the submission; the frozen submitted tex tables likewise sit next to the
    table generator as byte-diff references.
65. Static figure sources: import the authoring deck (`boundeo_figures [Autosaved].pptx`), the
    fig1 teaser PNG(s) from wacv_paper/incoming_figures, and the ~13 component rasters the
    verifier identified as embedded in M-F1/M-F2 into `figures/static/`, plus the 8 TikZ
    traversal-tree sources; `figures/data/{git10m_lazy__w0_nodes,costcurve__dense20k_forest_nodes}.csv`
    are KEEP_ASSET (the B1 reproduction boundary; their analysis-era producers stay archived).
66. Text lane needs `OpenClipEncoder.encode_text` and its tokenizer: keep them (the text-tower
    caches are built through this encoder registry).
67. Query-encoder option: the eval harness keeps an encode-role seam (`role='gallery'|'query'`)
    so a checkpoint trained with `query_encoder: separate` can be scored; the second full
    VisionEncoder path is still dropped.
68. ZoomEye details: keep `top_logprobs=20` (the value every paper run used); keep the
    `query_image_sha256` check as a semantic input assertion (crop rule still reproduces the
    manifest's query image); the run manifest keeps `n_nodes`, `n_roots`, `seed`, `run_id` and
    the `n_queries_{requested,complete,failed}` names because the S-T7 analyzer reads them;
    `test_zoomeye_driver` is rewritten to the two-engine surface in the same change.
69. Determinism tests: keep the canonical-initialisation contracts for `train_sizeaware` and
    `train_tdm` (trainer reset must reproduce the seeded construction, within the FP tolerance
    policy); they are contracts, not process residue.
70. Move the crop fill-behaviour assertions (off-tile margins filled with the normalization
    mean) into `test_query_crop`; keep a cascade cell in the S-T5 emitter test asserting the
    forward-equivalent pricing of ruling 56; keep a cross-artifact endpoint check (visited-set
    reach/plain-rank must reproduce the router records' endpoints) as part of the numbers gate.
71. Traversal semantics: exact-cap prefix for best-first everywhere (ruling 9). Beam-derived
    rules (per-level beam, level-sync top-K, greedy path, attention sampling, ZoomSearch) keep
    their honest whole-child-batch charging as documented; the S-T9 "Best-first R@10"
    reference column is regenerated with the exact-cap best-first and flagged for camera-ready
    if it moves.
72. Launcher consistency: `scripts/policy_timing/ops_decision_strip.sbatch` REMOVE (with
    decision_strip.py, ruling 50); `scripts/rerank_all_arms/ops_rerank_all_arms.sbatch` is
    superseded by the unify-worktree `ops_unified_c_replay.sbatch` (preserved) and both fold
    into the rerank stage config.
73. `scripts/make_tables_v2.py` / `policy_table.py` default output paths that point into
    `docs/paper_v2` are replaced by `paper_artifacts/` paths in the rewrite (ruling 13).
74. Untracked files slated for ARCHIVE (paper/figs_incoming sources, ops_*.sbatch, TGI-only
    scripts, export_*.py, D7/D8/D11/D12 outputs, B1 v3.pdf) must be committed to the archive
    branch before the tag is cut; a tag does not preserve untracked files.
75. Byte-exact figure regeneration is not a goal; the figure gate compares plotted values, not
    PDF bytes (matplotlib version drift is acceptable, and is recorded in the lock).

## Owner rulings (answers to the ASK list)

76. Git: archive commit a9986ec + tag archive/geodive-submission-2026-09-01 cut on the old worktree
    (branch geodive) and pushed to origin; the lean branch geodive_lean is committed step by step.
77. TGI regeneration covers ALL arms: core image lane, comparison arms (OTM, VAS, RL BC), ZoomEye
    systems, and the text lane; order at the orchestrator's discretion (core -> text -> comparisons
    -> ZoomEye). Up to 3 concurrent self-launched Slurm jobs.
78. Full adapter retrain (about 7 A100-hours) is APPROVED as a second lineage (fresh checkpoint ->
    cache -> numbers) alongside the released-checkpoint lineage that must reproduce `submitted`.
79. Numbers profiles: `submitted` first and default (exact regeneration of the PDF cells), then
    `camera_ready` with the unified cells; both ship, one config key selects.
80. query_encoder `separate` = two named LoRA adapter sets (query, gallery) on one frozen backbone.
    No second full backbone.
81. Bound-head pinball (q=0.99) is the default and the paper method; trapezoid stays available as an
    alternative kind. The joint `loss.bound` training option ships with kind=pinball as its default
    kind and enabled=false (the released adapter was trained without it).
82. Text lane: ported under one roof with the same simplification; NO author attribution anywhere
    (no personal names in code, docs, configs, file names). Supersedes the 'credit provenance'
    recommendation in ACCOUNTING.md ASK 2.
83. License: Apache-2.0 (the tracked LICENSE file); the old README MIT sentence is dropped.
84. Publication: stay in github.com/mvrl/boundeo for now with geodive_* branches; a fresh public
    repo is a later decision (org placement unresolved). Disk cleanup on the Mac is handled by another
    agent; no action from this track.
85. End branches: the finished lean tree is delivered as TWO end branches in mvrl/boundeo:
    `geodive_submitted` (default profile `submitted`, artifacts bundle = the submitted cells, exact
    regeneration) and `geodive_camera_ready` (built on top of it; default profile `camera_ready`,
    unified cells, corrected labels). Same code, different default profile and bundle. `geodive_lean`
    is the working branch that feeds both.
86. GPU budget: unlimited for a FULL recreation of everything (retrain lineage, caches, all arms,
    ZoomEye systems, text lane). Prioritize by wall-clock and the 3-concurrent-job rule only.
87. Pinball placement (fact check on the submitted recipe): the LoRA adapter stage trains with one-way
    i2i InfoNCE only (deployed config: bounds.mode none, i2i_bound_mode false, use_li_bound false);
    the pinball loss (paper Eq. 4, q=0.99) trains the bound head on cached embeddings in the fit stage.
    The joint `loss.bound` adapter option therefore stays enabled=false in the submitted profile; a
    joint-bound retrain is an optional new experiment, not a regeneration item.
88. Cross-machine bit-exact fit goldens are invalid by construction (TGI x86 run: 4 fit-hash tests
    failed, 180 passed with the same lock and artifacts). Frozen fit hashes are platform-fingerprinted:
    exact on the fingerprint that froze them, metric tolerance plus same-machine determinism elsewhere.
    Reference root on TGI: /projects/bdbk/hiqbal/geodive_reference (symlinks to boundeo_danbase bound
    cache and boundeo_unify/results/unified_2026-08-28).
89. Cache subsets: the only scientific site subset is the text-lane evaluation set (74 sites, 6,610
    tiles, 4,522 caption queries); it becomes a named subset profile when the text lane lands, sourced
    from the text-lane artifacts, not a hand-typed list. No other subset profile ships.
90. Cache schema: `query_ids` stays OPTIONAL so the released cache validates unchanged; newly built
    caches always write it. The numbers gate compares targets/categories/gaps for the released cache
    and additionally query ids for regenerated caches.
91. CLI: `--preset` joins the common overrides (eighth flag) so one stage YAML with several presets can
    be run per preset from a launcher without generating config copies. Local uv upgraded to 0.12.9
    (standalone install), so `[tool.uv].required-version` is restored to ">=0.11" at the next shared-file
    boundary and the lock is re-checked under it.
92. First cluster gate (job 170354, fresh CUDA fits, image.router_all_arms): cosine, oracle, sizeaware,
    direct_pinball, variance_fixedk, zoomaware, zoomeye_b10 reproduce the canonical bundle exactly at
    display precision (CPU-vs-CUDA drift question CLOSED: the paper heads reproduce on CUDA). tdm and
    zoomeye_b00-b08 mismatch: (1) lean tdm trained with n_neg 2 (shared fit block) instead of the paper
    path's neg_mode level / n_neg 4 -> head-owned fit defaults move into the registry; (2) zoomeye
    blend (z-normalised cosine + direct_pinball with quadratic depth schedule) differs in the blend
    itself -> golden priority-hash test against the old path. Submitted TDM reference cells come from
    results_pull/tdm_fix_verify/verification.json (fixed trainer), not the unified bundle's tdm arm.
93. Budget-sweep cluster gate (fresh CUDA fits): sizeaware, cosine, oracle exact on all 19 budgets;
    direct_pinball exact except ONE record of 285,000 (one query at 1.5 percent) that moves three cells
    by 0.01; zoomeye_b00 mismatches for the blend reason in ruling 92. Gate policy for `submitted`: a
    cell that differs by exactly one display unit AND is backed by at most 0.01 percent differing
    records in that arm is reported as a BOUNDARY match (pass with the record count printed), never
    silently rounded away and never a failure; any larger or unexplained difference fails.
94. Cluster gate, remaining descent presets: mechanism_arms EXACT (360,000/360,000 records, 96/96
    cells: variance_fixedk, variance_blom, sizezoom, sizeaware, direct_pinball, oracle all reproduce on
    fresh CUDA fits). adaptive_fine: cosine and sizeaware EXACT (records, cells, all 18 tau selections);
    the lean preset also ran direct_pinball, which the canonical adaptive_fine artifact never contained
    -> preset arms are set to the artifact's arms [cosine, sizeaware]; adaptive direct_pinball rows come
    from adaptive_maxsim. adaptive_maxsim records carry a ranker column (plain, maxsim) so the scalar
    record gate's (seed, query, arm, budget) key collides -> adaptive_maxsim is gated by the rerank gate
    (ranker-aware), and compare_numbers must reject or key by ranker instead of raising.
95. OWNER REPRIORITIZATION (2026-09-02 evening): full ZoomEye MLLM inference regeneration is NOT needed
    now (keep the ported analyzer/harmonizers and the frozen ZoomEye outputs as inputs; no vLLM job).
    Priorities: (1) simplification of the codebase, (2) usability for others (they will bring different
    data; keep that in mind without building for unknown cases). Style target: github.com/mvrl/TTE ->
    purpose-named top-level folders (library package + train/ + eval/ style), plain scripts with short
    flags (`--config`, `--data_dir`, `--device`), one config per script, a short README per folder, no
    long option strings, no ceremony. Order of work: clean code -> recreated results -> further
    cleanup for camera-ready.
96. Target shape (from the TTE reference, mvrl/TTE: 26 files, tte/ library + train/ + eval/ folders,
    `python train/train.py --config train/config.yaml`, `python eval/eval_range.py --model_path ..
    --data_dir .. --device ..`): after steps 9-13 merge, one restructure step ("shape") moves the lean
    tree to: top-level `geodive/` library (tree, search, protocol, bounds, adapter, cache, data,
    metrics, records, io), `train/` (train.py, export.py, config.yaml, README), `eval/` (cache.py,
    fit.py, descent.py, rerank.py, compare.py, configs/, README), `paper/` (tables.py, figures.py,
    qualitative.py, verify.py, artifacts/, README), `launch/` (sbatch), `tests/`. Thin argparse scripts
    with short flags; configs lose the `schema_version`/`run`/`paths` boilerplate (roots come from
    GEODIVE_* env vars, device/seed/output from flags); one small YAML per experiment instead of
    multi-preset files with repeated blocks; `src/` layout dropped (hatchling packages = ["geodive"]).
    The `geodive` console script may stay as an alias, but READMEs show the script commands. Tests
    stay green across the move (they are the safety net); the numbers gate re-runs after it.
97. OWNER (2026-09-02): two flavours. The development branch (`geodive_lean`, later `geodive_dev`)
    keeps every smoke, regression, parity and golden test plus the fixtures and the numbers gate; the
    shareable end branches (`geodive_submitted`, `geodive_camera_ready`) ship the same code WITHOUT that
    test apparatus (at most a tiny smoke test), so the shared repo reads like TTE. The shareable branch
    is produced from the dev branch by a scripted strip (list of paths), never hand-edited, so the code
    stays identical.
98. Cache regeneration gate (job 170379, lean `geodive cache` from the released checkpoint, H100,
    3 minutes): identity EXACT (20,608 node ids in order, the same 5,000 queries, anchor/gap rows,
    dzoom, targets, size fractions identical); embeddings agree to min cosine 0.9994 (gallery) /
    0.9990 (query), max abs 5.7e-3, mean 2.3e-5. Normalization is therefore correct (a wrong mean/std
    would move cosines far more); the residual is a precision/kernel setting to be matched
    (autocast/TF32/batching) and re-run; the released cache remains the `submitted` input artifact.
99. Text lane (step 10, commit da637a0 on geodive_lean_text): the paper's text tables (supp text
    encoders, main text rows) use only exhaustive, cosine, scalar (direct pinball) and size-aware arms;
    the ported 12-arm `text.gallery_s74_ext` catalog still names the cut distributional arms
    (dist_evt, dist_offset, dist_mu_only) -> remove them from the preset at integration. The text
    functions are exposed as typed configs/callables but not yet routed through the generic
    train/cache/descent executors (built in parallel) -> wiring is an explicit integration item after
    the step-9 boundary merges (Warden merge plan + step 13c).
100. Merge decisions (Warden mission 1, 2026-09-02 evening): train merges after step 7j commits;
     text lane's cache/subset.py survives (7g's stage mode/test ported onto it); config.py is split
     (train_config.py, compare_config.py pattern) rather than raising the 600-line cap; zoomeye branch
     is rebased onto the post-text merge by a codex worker (step 11b) reconciling compare_config,
     stages/compare and --preset to step 9's design; ruling 94's adaptive_fine arms applied at the
     train merge; 13b commits per phase; 13c gains a DEFERRED-TO-13B verdict; MRR unit unified
     (descent emitted percent, rerank a fraction).
101. Static figure assets: the 177 MB under figures/static never enters the lean branch. Only small
     author-drawn sources (< 2 MB each) stay in-repo; every removed file is listed with its sha256 in
     paper_artifacts/static_manifest.json pointing at archive commit a9986ec; the figures stage fails
     with `static: expected <path>, got missing` when an asset is absent.
102. Encode-path parity (step 7j, commit dd89e52 on geodive_lean_train): preprocessing and CPU forward
     are bit-identical to the old path on the worst-case inputs (pixel tensors max abs 0; CPU
     embeddings identical after the wrapper's final normalization). The released cache was produced
     with CUDA TF32 (matmul + cuDNN + float32 precision "high"), batch size 128, and a stable sort of
     gallery/query inputs by imagery source row with inverse restoration; the lean cache stage now
     mirrors all four seams. The remaining residual is GPU kernel reduction order; job 170389
     measures it on the full cache. The released cache stays the `submitted` input artifact.
103. Cache regeneration 2 (job 170389, all four producer seams matched, same torch 2.5.1+cu124 and
     cuDNN 90100 as the old venv): identity exact; embeddings max abs 5.1e-3, mean 1.9e-5, min cosine
     0.99913 (gallery) / 0.99896 (query), 0 rows bit-exact. The residual is therefore GPU/kernel-level
     (TF32 kernel selection or a different GPU model for the original run), not code. Accepted: the
     released cache is the `submitted` input artifact; the regenerated cache's effect on paper cells is
     measured by job 170391 (router preset on the regenerated cache) and reported as the
     cache-regeneration reproducibility statement.
104. Rerun with the parity fix (job 170380): the lean descent stage reproduces the canonical unified
     bundle EXACTLY for every router arm (540,000/540,000 records, 144/144 cells, tdm and
     zoomeye_b00-b08 included) and the budget sweep (1,140,000/1,140,000, 304/304). The submitted
     profile still fails on 12 TDM cells because the PAPER's TDM row was adopted from the tdm-only
     fixed-trainer verification run (reach 64.84 / R@1 40.53 / R@5 56.51 / R@10 60.70 at 10 percent),
     which differs from the bundle's 13-arm tdm (63.65 / 39.74 / 55.41 / 59.59). Step 7k determines
     the mechanism (arm-order RNG coupling is the prime suspect) and gives the lean a first-class
     preset that reproduces the submitted cells, or documents why it cannot.
105. Regenerated-cache ranking impact (job 170391, router preset on the lean-regenerated cache vs the
     canonical bundle): 769,246 / 780,000 per-query records identical (98.6 percent); 28/208 cells exact
     at display precision, median cell move 0.07 points, max 1.30 (the max sits in the TDM arm whose
     submitted source differs, ruling 104). This is the reproducibility statement for "regenerate the
     cache on other GPU hardware": outcomes for about 1.4 percent of queries flip at the margin and
     table cells move by hundredths of a point. The released cache remains the submitted input.
106. Comparison-arm regeneration launched on the merged deploy (geodive_lean_src @ d16a9fa): job 170413
     rl_pointer.image_ninecell (about 30 GPU-hours, one job), then mechanisms.paper, then vas, otm,
     tdm, otm_control sequentially in one slot (Marshal's order, ruling by orchestrator).
105a. Reproducibility statement numbers (Marshal, from router_regen.gate_submitted.json, tdm excluded
     per ruling 104): 192 cells, max move 0.34 points (zoomaware and direct_pinball reach at 10
     percent), median 0.05; per-arm max from 0.02 (oracle) to 0.34. Slot policy: never cancel 170354;
     compare_short4 (vas, otm_fullgrid, tdm, otm_control) takes the next free slot; rerank-only runs
     only if 170354 times out without output.
107. Merge outcome (Warden mission 2): geodive_lean HEAD 554887a = steps 2-12 + 7g/7h/7i/7j merged;
     full reference suite 322 passed / 2 skipped; largest module 581 lines. Decisions: 13b deletes the
     duplicate configs/compare_text.yaml; the relaxed compare-preset resolver (partial catalogs) stays;
     archive-only static sources stay gitignored with sha256 enforced on tracked files until 13b fixes
     the external root; step 13 starts with a `-rs` run; the step 7k result merges after step 13's
     first gate. Step 13 launched on 554887a.
108. Mechanisms compare (job 170414, 1h21m): the in-job gates failed on a naming defect (dotted output
     stem + with_suffix -> `mechanisms.records.npz`); fixed in 13c. Interactive gates vs the
     mechanisms_v3 references: attention 1/12 cells, greedy 0/12, zoomsearch 0/12 (+1 boundary),
     levelsync 4/12 (10 percent exact; 5 percent reach 44.49 reference vs 4.90 lean, and the reference
     is non-monotone 5 > 10), beam 38-89 percent records exact with seed 1 worst by 3-4 points.
     Consistent with the accounting's camera-ready fact that S-T9 mixes OLD-cache greedy/attention/
     ZoomSearch rows with v3 level-sync and corrected-TDM beam rows: a mechanism-parity audit (step 9b,
     sibling worktree) must establish per reference row which cache, heads, config and seeds produced
     it before any lean defect is claimed; levelsync 5 percent and beam seed 1 are the two rows that
     could still be lean-side.
109. Slot policy: compare_short4 launched into the free slot (job id in memory); rerank-only may be
     launched by Marshal when 170354 ends without output (single pre-validated script).
110. Submitted-TDM mechanism (step 7k): the verification run used the older runner blob (commit
     4682f93) that fitted TDM with the OUTER seed for every fold (seed=seed), whereas commit 5467d19
     and later (the unified run, and the lean) use the labeled per-(seed, fold, arm) seed. Not arm
     order, folds, cache or bootstrap. The lean adds preset image.tdm_paper reproducing the outer-seed
     mapping; CPU replay equals the old direct-seed CPU replay on all 15,000 seed-0 records and the
     preserved H100 cells within 0.02-0.10 points (hardware). The submitted profile sources TDM cells
     from that preset; a GPU run (descent_tdm_paper.sbatch, prepared) confirms at display precision
     when a slot frees, ahead of the rerank-only fallback.
111. VAS compare (job 170630, preset vas.paper_fullgrid): the VAS policy arm reproduces the reference
     EXACTLY (32/32 cells, 120,000/120,000 records). The size-aware baseline printed in the paper's
     comparison tables (59.76 / 83.43 / 89.90 at 10 percent) is the canonical budget_sweep cell, not
     the VAS producer file's own refit baseline (59.56); gate every comparison-table size-aware row
     against the canonical descent cells and treat the producer files' own baselines as non-paper.
112. Step 13 (reports/verify) on 554887a: the submitted profile reproduces all six standalone TeX
     tables on every non-comment line (direct Overleaf diffs empty) and seven inline cells; the
     33-asset manifest and PROVENANCE.json (S-P1..S-P6 sources, seven profile flags) are generated; the
     descent config's repeated fit blocks are collapsed into stage defaults with frozen resolved values.
     Camera-ready S-T9 (exact-cap mechanism rows) needs a cluster regeneration under a declared
     camera-ready root (job 170414's mechanisms output after the 9b audit settles naming and
     provenance). Two prose gaps stay explicit in PROVENANCE.json (learned-stop encode range, continental
     tile counts). End branches are created after 13c/13b by the orchestrator.
113. Step 13 accepted (Warden eval: six emitted tables diff 0 non-comment lines vs Overleaf; tables and
     ledgers byte-identical to the reference copies; gate pass). Committed 87a9e95; 7k merged 2021969
     (307 tests). Findings passed to 13c: absolute machine paths inside tracked artifacts
     (manifest.json, PROVENANCE.json, prose_controls.json) and a manifest test that only passes here;
     report/verify outputs default to a path that overwrites the tracked manifest when the results
     root is the checkout; report must state where rulings 93/94 landed. 13c launched on 2021969.
114. Comparison gates from job 170630 (Marshal): tdm.paper 16/16 cells EXACT vs the unified router
     tdm arm (labeled-seed mapping; the submitted cells await the image.tdm_paper GPU run, ruling
     110). otm.image_fullgrid FAILS: 0/96 cells (2 boundary), 457,846/480,000 records, divergence
     growing with the on-policy round and seed-specific; VAS exact rules out the shared paths ->
     step 9c OTM audit (sibling worktree geodive_lean_otm from 2021969) establishes the mechanism or
     the reference's own GPU nondeterminism and encodes the outcome in the gate. Marshal's gate key now
     rounds budget_pct to 0.01 (lean stores requested_cap/N*100).
115. Mechanisms audit (step 9b, branch geodive_lean_mech): (1) the lean level-sync passed a fixed width
     512 while the old producer selects the width per budget by (mean-cost error, validation hit rate,
     width); restored (CPU replay: old selected [128,256,512] per fold for seed 0; 5 percent reach 32.60
     vs 32.58 historical, 4,966/5,000 endpoints). (2) The v3 non-beam rows (attention, greedy,
     level-sync, ZoomSearch) used a float16 size-aware sidecar exported with the base seed per fold
     before the trainer's reset correction; that sidecar is absent, so those submitted rows are sourced
     from the reference files in the submitted profile and regenerated in camera-ready. (3) Beam drift
     is fitted-TDM-state drift (discarded heads; seed-matched diagonals dominate), sourced likewise.
     (4) Every old non-beam file emits a sizeaware comparator arm; the lean preset now emits one
     nominal-budget exact-cap sizeaware arm. (5) Dotted-stem naming fixed on this branch. Source map =
     MECHANISM_PROFILE_SOURCES / mechanism_profile_reference (executable). Camera-ready S-T9 requires a
     cluster rerun of the fixed mechanisms preset (deploy geodive_lean_mech_src).
116. S-T9 submitted sources (Warden, read-only row-by-row check of the printed cells in
     sec/x_supplementary2.tex against results_pull; table in SP/build/guard/warden_st9_sources.md):
     the four per-level beam rows come from results_pull/tdm_adopt_v2/r2/beam/ambient111.json
     (table.tdm.<W>.beam and .bestfirst); greedy single-path, attention sampling and the
     ZoomSearch-style row come from results_pull/mechanisms/{greedy_path,attention_sampling,
     zoomsearch_transplant}.json with their own `sizeaware` comparator; the three level-synchronous
     rows come from results_pull/mechanisms_v3/levelsync_fixed_w512.json (the v3 sidecar). The
     `submitted` profile sources exactly these files (MECHANISM_PROFILE_SOURCES already does; step
     13's report.yaml keys mechanisms_submitted / mechanisms / mechanism_beam encode the same); the
     tree keeps ONE executable source map that aggregates and publish consume (13b acceptance item),
     and camera-ready regenerates every non-beam row from the current cache.
117. Cluster (Marshal, 22:44): job 171079 = descent_tdm_paper launched (train deploy fee8896). Short4
     totals: vas PASS, tdm exact vs unified, otm.image_fullgrid and otm.image_sizeaware_control FAIL
     with the same on-policy signature (control: 175,944/180,000 records; r0-r2 0/9 cells; r3 1 exact
     + 2 boundary) -> step 9c input. Correction: the submitted level-sync 5 percent cell is 4.9
     (levelsync_fixed_w512.json), which the lean run produced exactly; the earlier 44.49 figure came
     from the wrong reference file (levelsync_topk.json). compare_mechanisms_v2.sbatch prepared on the
     mech deploy with a camera-ready results root; launch order 171079 -> rerank_only (conditional)
     -> mechanisms_v2.
118. Submitted TDM row REPRODUCED on H100 (job 171079, preset image.tdm_paper, 3.5 minutes): 12/12
     cells equal verification.json (5%: 37.15/23.80/32.91/35.17; 10%: 64.84/40.53/56.51/60.70; 25%:
     90.01/55.51/77.55/83.76) and 45,000/45,000 records equal the verification run's own
     run_ambient111.records.npz. The submitted profile's TDM record reference is that file whenever
     TDM cells are sourced from image.tdm_paper (source-map item for 13b acceptance). With this, every
     submitted descent-side cell is reproduced exactly on the cluster. Job 171116 = camera-ready
     mechanisms rerun launched on the mech deploy.
119. Step 13c (review fixes) on 2021969: 45 findings FIXED, 5 REFUTED with evidence, 9 SUPERSEDED,
     3 DEFERRED to 13b (authorized). Dead modules removed (logging, timing, unused calibration
     pipeline, flat-evaluation API, LoRA shims); process-history terms purged; one masked metric
     function; name-independent normalization registry; unified data-root layout; dotted-stem naming;
     text lane routed through the generic executors. Warden evaluates, commits, merges the mechanisms
     branch, launches 13b.
120. 13c committed a9dc9f5 (323 tests); mech branch merged 0604427 (325 passed / 1 skipped;
     numbers_gate.py split: rerank checks -> reports/rerank_gate.py). 13b (TTE shape) launched on
     0604427 with acceptance items A1-A7. Lesson (Warden): overlapping scope between a running step and
     an audit brief (dotted stem, sizeaware arm) caused a seven-file conflict; future audit briefs name
     the owning step for shared fixes instead of duplicating them.
121. Level-sync protocol: the paper's S-T9 caption states "Level-synchronous rows fix the width at
     512" and the printed cells equal results_pull/mechanisms_v3/levelsync_fixed_w512.json (Warden,
     ruling 116). Step 9b's restored per-budget width selection reproduces the UNPUBLISHED
     levelsync_topk variant, not the paper. Decision: the paper preset uses fixed width 512; the
     dynamic width-selection path is removed (simplification) unless it is a one-line option; the
     submitted source stays levelsync_fixed_w512.json; camera-ready level-sync rows come from the
     fixed-512 run on the current cache (job 170414 output, 8/12 cells vs submitted with sidecar
     drift) or a rerun after the fix. Job 171116 (dynamic) is not a paper protocol run for level-sync;
     its beam, greedy, attention and ZoomSearch rows remain the camera-ready candidates.
122. Camera-ready S-T9 candidate set (Marshal gate of 171116 + 170414): beam rows from 171116 (0.05-1.27
     below submitted at matching encode percent, beam-minus-best-first gaps preserved), greedy /
     attention / ZoomSearch from 171116 (current cache; +0.15 to +13.6 reach vs the legacy-cache
     submitted rows, with the size-aware comparator moving by the same order, i.e. cache generation,
     not mechanism), level-sync from 170414 fixed width 512 (5 and 10 percent exact, 25 percent
     within 0.8, sidecar drift). Accepted as the candidate set; the printed size-aware column comes from
     budget_sweep (ruling 111). A final camera-ready mechanisms run follows the 13b deploy.
123. OTM audit (step 9c, branch geodive_lean_otm): four execution details fixed on the lean side (warm
     M1c fit seeded with the outer seed; per-query GEMV scoring order of the producer; independent
     best-first traversal per cap with one-decimal budget labels; update seed = seed*1000 + fold*100 +
     round). Final lean vs the archived CPU producer: 0 differing records in every round for seed 0
     fold 0 (15,248 records per round). The submitted CUDA artifact itself is not CPU-reproducible
     (239-571 differing records per round for that fold, max cell delta 0.7-3.3 points), so its gate
     needs a measured policy; a cluster rerun of the corrected preset (deploy geodive_lean_otm_src)
     decides whether CUDA-to-CUDA is exact. Merge after 13b.
124. Job 170354 completed (9h32m): the rerank paper.canonical stage alone took 8 hours on one H100
     (query_batch 4, three candidate universes, full-gallery MaxSim) and wrote rerank/paper.{json,
     records.npz,universes.npz}. The old exhaustive+canonical rerank took about 1 hour, so the lean
     rerank stage needs a performance pass (batching, single kernel over universes) as a 13b/13d
     acceptance item; correctness is judged by the rerank gate on this output.
125. Rerank gate on job 170354's output: 341/551 reference cells match; 210 mismatch with one
     signature: every MaxSim R@1 cell about 17 points low (oracle full-gallery MaxSim R@1 69.56 vs
     86.38 = M-T2) while R@5/R@10 are within 0.1-0.3 and plain cosine cells match -> the lean MaxSim
     ranks the true target first far less often but keeps it in the top 5: a one-line semantic
     difference (direction, token set, normalization, universe, tie rule). Step 8b (worktree
     geodive_lean_rerank from 0604427) finds and fixes it on a fetched slice of patch tokens.
126. Rerank gate detail (Marshal): exhaustive universes PASS (M-T2 cosine 61.96/86.50/93.22,
     full-gallery MaxSim 86.38/97.24/98.84, top-200 MaxSim 86.38/97.30/98.88), all plain surfaces PASS
     (plain records 15,000/15,000 at 5/10/15/25 percent, one ruling-93 boundary at 1.5). Every
     visited-set MaxSim surface fails on R@1 only, and per query the lean MaxSim rank equals the
     reference or is exactly +1 (10 percent: 11,637 equal, 2,817 at +1; never -1 or +2): one intruding
     candidate per affected query, a tie rule or a self/duplicate node in the visited cohort. Step 8b
     owns the fix (CPU repro on the affected queries first). Camera-ready source policy: rerank/paper.json
     supplies the exhaustive-universe and plain cells; MaxSim R@1 cells are held until the fix.
127. MaxSim rank-1 defect found (step 8b, branch geodive_lean_rerank): the visited-set ranker scored the
     target in a separate kernel shape and then recomputed it inside each candidate chunk; the two
     values differ in the last float bits (42.458255767822266 vs 42.45825958251953), so under the
     strict-greater rule the target outranked itself and every affected query lost exactly one place.
     The old code scored all shortlisted candidates in one vector and located the target within it.
     Fix: exclude the target index from the competitor mask (same guard for the full-gallery path).
     Kernel, membership, direction, aggregation and the strict-greater convention are unchanged. Two
     confirmations remain: a real-slice check on one of the 2,817 affected queries, and a cluster rerun
     of the corrected stage to close all 210 MaxSim and paired cells (the stage needs the batched
     visited-set API first; row-at-a-time scoring is what made it 8 hours).
128. Step 13b (shape) complete at ad65bdd, five phase commits: top-level `geodive/` library (115 files,
     19,261 lines, largest module 578) with `train/` (9 files), `eval/` (59, mostly per-experiment
     configs), `paper/` (10 executable plus artifacts and assets), `launch/`, `tests/`, `tools/`,
     `envs/` beside it. Every stage is a plain script taking `--config` plus at most
     `--output --overwrite --dry-run --device --seed`; the `--preset` flag, the stage dispatcher,
     `cli.py`, `src/` and `docs/` are gone, replaced by per-folder READMEs. The clean-clone check
     passed. Open: the camera-ready exact-cap S-T9 artifact is absent locally so that profile
     fail-closes; the rerank performance work stays on its own branch.
129. Step 13b accepted (Warden II, independently verified: 387 tracked files, no src/ cli.py stages/
     docs/ configs/, fresh clone plus seven script dry-runs, strip tool 387 -> 299 files with the
     stripped tree importing and smoke-testing, reference suite 387 passed on a clean clone, all eight
     acceptance items met). Merged: OTM parity 28853e1, OTM per-round hashes re-derived and frozen
     68b0e99, MaxSim fix afe07f7, contributor notes restored 4c190b2 (phase 4 had deleted CLAUDE.md
     against the approved strip list). Full reference suite on 4c190b2: 395 passed, 2 skipped.
     Step-14 deploy-ready commit: 4c190b2.
130. Follow-up rulings: (D6) the 21-minute OTM golden stays reference-marked and additionally gets a
     `slow` marker skipped by default, so contributors get a fast suite while merges to geodive_lean
     run everything; (D7) ruling 122 is narrowed to non-beam rows: camera-ready beam rows stay resolved
     to the submitted beam file until a final mechanisms run exists and its beam rows gate cleanly, and
     the intent lives in the executable source map; (D8) the README test section is reworded so it
     reads true in both the development and the stripped shareable tree. Retiring the text-lane OTM and
     RL pointer presets costs the paper nothing (no such row exists in the manuscript).
131. Newcomer readiness pass (Warden II, read-only on a clean clone): 11 of 12 documented commands
     dry-run cleanly and every failure names its field, but six documentation gaps block a stranger:
     no command runs on a fresh checkout (smoke configs need artifacts only the tests synthesize),
     `uv sync --locked` under-installs for the documented figure command, the expected data layout and
     the data:/results:/ckpt: prefixes are undocumented, the root train example omits the cpu device
     while shipped configs pin cuda, the uv version floor is unstated, and `--dry-run` is nearly
     undocumented. All six are fixed in one README commit before the deploy. The data-layout table is
     the centrepiece: relative paths only, one line per entry saying what the file must contain, and an
     explicit note on which names are arbitrary. The README also states in one sentence each what the
     repository reproduces and what it deliberately does not.
132. Readiness fixes shipped in f857e4f (documentation only, verified from a clean clone): a scope
     section naming what is reproduced and what is deliberately absent, the install command corrected
     to --all-extras, a dry-run quick check as the first command on a new machine, and a data-layout
     table of eleven root-relative paths, each with its root and one line on required contents, with
     fixed names distinguished from the reader's own choices, plus the tile-id convention and the
     path prefixes. Every row was read out of the code. Gate suite with the slow golden: 396 passed,
     2 skipped. STEP-14 DEPLOY-READY COMMIT: f857e4f.
133. Step 8c (rerank batching, branch geodive_lean_batch): a batched visited-set path proven identical
     to the row-at-a-time path bit for bit (exact ranks plus raw uint32 comparison of every float32
     target score, including the canonical NaN for an unreached row, over ragged widths, a padded
     batch, a shortlist shorter than the batch, and a tie), measured 6.5x faster on CPU, batch size
     exposed as a config key, full reference suite 396 passed. Warden II evaluates and merges; it is
     the last local work item before the tree freezes for the cluster run.
134. Step 8c accepted and merged (0c56d7f). Warden II verified by MUTATION, not by reading: removing
     the target-exclusion term fails the two ruling-127 tests, and it found a real gap the worker's
     suite missed, namely that dropping the candidate mask lets padded slots (which point at gallery
     row 0) compete, reproducing the ruling-125 signature for every row narrower than the shortlist;
     all seven existing tests passed under that mutation, so it added one that fails under it. Its own
     differential check ran 180 rows over ragged widths 2-260 with unreached rows and three
     shortlist/batch settings: zero rank or score-bit mismatches; its independent speedup measure is
     4.25x. Full slow suite 398 passed, 2 skipped. LOCAL WORK COMPLETE. Step-14 deploy commit 0c56d7f.
135. Carried to the cluster run: (P8c-1) bit equality between the batched and row paths is CPU-only
     evidence and the kernel sees a different tensor shape per path, which is exactly how ruling 127
     arose, so the first cluster rerank scores one slice with visited_batch 1 and compares, converting
     the assumption into a measurement; (P8c-2) the shortlist top-k is now 2-D masked, so a cosine tie
     at the shortlist boundary could select a different cohort, untested and unobserved in 180 rows.
136. OTM arm now reproduces the submitted artifacts EXACTLY on the cluster (job 171187, corrected
     producer details from ruling 123): otm.image_fullgrid 96/96 cells and 480,000/480,000 records
     exact against both otm_fullgrid and otm_timed; otm.image_sizeaware_control 36/36 cells and
     180,000/180,000 records exact; recomputed-from-records cells 128/128 and 48/48. Before the fix the
     same presets gave 0/96 cells and 457,846/480,000 records. Ruling 123's open question is closed:
     CUDA-to-CUDA is exact, no tolerance policy is needed for OTM, and the submitted OTM rows can be
     regenerated rather than artifact-sourced.
137. Deploy for step 14: /projects/bdbk/hiqbal/geodive_lean_final_src at commit 0c56d7f. The command
     surface changed with the restructure, so every previously prepared launcher must be rewritten:
     no `geodive` entry point and no `--preset`; stages are `python eval/<stage>.py --config
     eval/configs/<experiment>.yaml` and likewise under paper/ and train/.
138. Owner directive: run a fresh-eyes review pass to find odd or vestigial code and simplify further,
     and require every README to carry a working guide with example commands that are PROVEN by running
     them (locally, or read-only on the cluster deploy) rather than asserted. Seven codex reviewers
     launched over disjoint slices at commit 0c56d7f, strictly read-only, each writing only its report:
     five cold (core library, comparisons, reports, model and data, run surface) with no design context
     by design, and two adversarial with the rulings available (dead and duplicated code with a call
     graph and counts, and test efficacy by mutation reasoning). The run-surface reviewer additionally
     extracts every README command, runs each one, reports per-command results, and proposes the
     missing guide text per folder as a diff-ready block without editing.
139. DEFECT found by running the deploy (not by reading it): all four shipped rerank configs set
     `patch_cache: results:caches/image.patches`, and the sibling names are derived with
     Path.with_suffix in maxsim.py:46-47 and cache/schema.py:217-218, which REPLACES `.patches` rather
     than appending, so the loader opens `image.gallery.npy` and every rerank config is unrunnable as
     written (job 171234 died in 57 s). Same dotted-stem class as ruling 108, and the correct helper
     already exists as io.py::artifact_sibling. The writer at cache/patches.py has the same derivation,
     so writer and loader agree only when the stem has no dot. Fix: use artifact_sibling for every
     sibling derived from a caller-supplied stem, audit all 38 with_suffix uses, and add two tests, a
     dotted-stem write-then-read round trip and one asserting every shipped config's cache and
     patch_cache stems resolve to files the loader would open. The second test is the one that would
     have caught this, so no config can ship unrunnable again. Lesson recorded: a config is not
     verified until something has run it.
140. Shareable branch created: `geodive_submitted` at 3f2d3a3, produced by tools/make_shareable.py from
     development commit 2472b82, never by hand. 316 files against the development branch's 390. Removed:
     tests/{unit,integration,smoke,fixtures}, tests/conftest.py, the module-size allowlist, the gate
     reference ledgers, tools/, and the contributor notes; one import smoke test remains. Verified in a
     fresh environment: `uv sync --locked --all-extras` succeeds, the smoke test passes, and all eight
     stage scripts dry-run cleanly. Two corrections went in first: the builder listed untracked
     working-tree files (`git ls-files --cached --others`), so local material could reach a shared
     checkout, now tracked-only with a regression test; and the reference tables and figures now STAY in
     the shareable tree, since a user must be able to compare their own regenerated output against the
     published values, while only the ledgers are development-only. The branch will be regenerated from
     the same script after the review fix campaign lands.
141. Fix campaign progress: four of five review branches merged into geodive_lean (gate integrity,
     guides, comparison arms, model and data) at 2c3cc1f with 403 tests passing; the core-library
     worker is still running. Two compatibility defects were found and fixed while merging, both of
     which made reproduction from the released artifacts impossible: sibling artifact names were
     derived by suffix replacement so every shipped rerank config resolved to a path nothing writes,
     and the patch sidecar was required although the published patch tensors ship as a bare pair. The
     sidecar is now optional with its checks retained when present. Three cluster jobs had reported
     success while doing nothing, because a stage failure was masked by the pipe to tee; every
     launcher now fails the job when its stage fails.
142. Camera-ready S-T9 exact-cap artifact prepared for installation: eleven rows, one per printed line
     at the encode percentage that line quotes rather than pooled across budgets, with the comparator
     taken from the canonical descent cells per ruling 111 and the substitution stamped per row, the
     redundant level-sync compatibility key documented as a copy, and the 5.0078 realized encode kept
     unrounded. The tables emitter must be changed to print the three explicit level-sync rows.
143. All five review-fix branches are merged. The core-library branch closed twenty-two findings,
     refuted two against the current base, and kept three deliberately because a module outside its
     slice imports them. Merging it conflicted with the comparison branch over compare_config.py;
     resolved per ruling 120 by giving the owning branch its whole slice, after confirming the core
     branch's separate change to that file (direct ConfigError imports) had already auto-merged.
     Merged tree: 427 passed, 42 skipped.
144. Branch plan reduced from four to three on the user's instruction. One development branch,
     geodive_lean, keeps every test and is never shared. Two shareable branches, geodive_submitted
     and geodive_camera_ready, are scripted strips with no tests. This is safe because verification
     of numbers and verification of code are separate surfaces: paper/verify.py is library code and
     survives the strip, so a collaborator can still prove a reproduction matches the paper without
     any test file present.
145. The strip list was wrong and shipped a tree that failed its own documented gate. The manifest
     names the seven reference ledgers among the artifacts the gate verifies, so removing them
     failed the required identities and cells checks. Found by building the tree and running the
     README command in it, not by reading. The ledgers now stay. The regression test generalizes to
     the class: no strip entry may remove any manifest-named artifact.
146. Shareable documentation is now generated rather than assumed. The builder drops blocks marked
     dev-only, and unbalanced markers fail the build. The root README gains a Verify section carried
     by both trees, holding the self-contained gate command, which was executed verbatim to confirm
     it exits zero. The pytest instruction is dev-only.
147. Bring-your-own-data closed the one place the repository forced a fork. Training already took
     every data path as a config key; the evaluation cache stage accepted only the literals
     dense20k and smoke and joined the fixed string dense20k to the data root. The dataset key now
     names a directory, validated at config load as a single component so it cannot climb out of
     the data root, and threaded into the cache identity so a cache built from one dataset cannot
     be resumed against another. That resume check existed but was vacuous while every dataset
     recorded the same name. Shipped configs resolve exactly as before.
148. The dry-run plan reported the overwrite policy as "mode": "error", which reads as a failed
     plan; I misread a healthy eighteen-hour cluster job on that string. Renamed to
     existing_output: fail | replace. Internal parameter untouched.
149. The shipped launchers had never been submitted to a real scheduler; every cluster job so far
     used ad-hoc scripts. Validated on Slurm with --test-only. Both GPU launchers name no partition
     and no account, so a bare submission is placed in the site default, which on this cluster is
     the cpu partition, and some of its nodes advertise no GPU. Fixed by documentation, not by
     hardcoding a site value: Slurm reads SBATCH_ACCOUNT and SBATCH_PARTITION from its own
     environment, and the guide now says so plus gives the no-cost placement check. Confirmed both
     halves against the scheduler. Also confirmed the whole shipped tree carries no usernames,
     project paths, or cluster hostnames.
150. Three duplicate stacks the reviewers flagged were checked rather than assumed. The systems
     traversal reimplementations and the entire second ZoomEye analyzer are already gone. Only
     numbers_gate/gate.py::compare_numbers survives, and it is genuinely reachable only from
     tests/integration/test_numbers_gate.py: the cluster gates called the specific gates
     (compare_head_records, cell_gate, rerank), never the composed one. SEQUENCED, not dropped:
     it sits in the package step16 is editing, so it is settled after that merges, and the question
     to pose is delete versus wire into paper/verify.py, not delete on a hunch.
151. Two further simplification candidates recorded for the same pass. Descent derives its recorded
     dataset from a substring of the dotted preset label rather than from an explicit key, which is
     now inconsistent with ruling 147. And the comparison configs carry both preset and arm_spec,
     which must agree and are validated against each other, so one of them is redundant dispatch by
     string. Both touch schemas owned by branches in flight; neither is a numbers defect.

152. The smoke chain now runs descent and rerank. `eval/configs/descent_smoke.yaml`
     and `eval/configs/rerank_smoke.yaml` walk the synthetic 30-tile forest, and
     `tests/smoke/test_stage_chain.py` covers both. A collaborator can now run
     every stage of the paper's pipeline without any real data. Proven inside a
     stripped tree, not only the dev tree.
153. The rerank replay check reads a score tie as record corruption. A descent
     records the target's ordinal position, counting a tied tile as ahead of it;
     the replay counts only strictly greater tiles. The check now accepts a
     stored rank inside the tie group and still rejects one outside it. It
     cannot move a number: `rescore_plain` returns the recomputed rank either
     way, so only the raise decision changes. Empirically the submitted image
     cache has zero ties in 5,000 queries x 20,608 tiles.
154. Seven finished worktrees lost their `.venv` (batch, stem, gates, docs, cmp,
     model, core). Each is ~1 GiB and `uv sync` rebuilds one in minutes. Only
     `geodive_lean` and the running `geodive_lean_cr` keep theirs.
155. Fallback/vestige audit run as 8 codex auditors -> 8 Opus refute-first
     verifiers -> codex fix workers, one isolated worktree each with disjoint
     file ownership (assets, fix2g, fix1b, fix1d, fixcfg, fixgate, fix1a; fix1c
     sequenced after integration because it shares verification.py and the
     numbers gate with fixcfg/fixgate). Only the verifiers' "Confirmed fixes"
     sections are implemented; refuted or downgraded findings are not.
156. RECIPE CHANGE (numbers unchanged): the three timed comparison recipes
     `eval/configs/compare_otm.yaml`, `compare_otm_control.yaml`,
     `compare_vas.yaml` resolved to device cpu while the published timing
     artifacts (`otm_timed.json`, `vas_timed.json`) record an NVIDIA H100.
     They now state `device: cuda` explicitly. Nothing under paper/artifacts
     changed; the fixture of resolved configs was regenerated (fix1d).
157. Camera-ready gate weakness (audit 1c, C15/C15b): the camera-ready
     allowlist lets arbitrary edits to five tables and the s_t9 ledger pass.
     Fix chosen: freeze the current camera-ready renders as
     `paper/artifacts/reference_tables_camera_ready/`, point
     `tables_camera_ready.yaml` at them, then delete the allowlists. The frozen
     files must be byte-identical to what the current profile renders (step16
     recipe); nothing is invented. Sequenced into fix1c after integration.
158. matplotlib lives in the `figures` extra, and three dev-tree test modules
     import it at module scope, so a plain `uv sync --locked` fails collection.
     Documented dev setup is `--all-extras`, stripped trees carry no such
     tests. Ruling: guard those three modules with `pytest.importorskip`
     (explicit skips, not silent), no packaging change.
159. Static editable figure sources archived under tag
     `archive/geodive-lean-static-sources-2026-09-03` (commit d5ba69c); the
     ledger keeps every sha256 and now points at the tag. Fifty files left
     the tree; both gate profiles and all nine figures byte-identical.
160. Two dependency extras (`train`, `systems`) and `tqdm`/faiss dropped as
     unused (fix2g); lock 150 -> 146 packages. ANN provenance note added to
     eval/README pointing at the old tree's `scripts/ann_query_seconds.py`.
161. Job 170413 (RL pointer nine-cell rerun on the lean code) FAILED its gate:
     4,830/90,000 records differ, per-cell deltas to 6.6 pp; published bc@10
     headline (-22.153 pp, CI [-29.078, -16.032]) unaffected (rerun shift
     -0.593 pp). The operations agent's "retraining nondeterminism" diagnosis
     was REFUTED by an Opus verifier: nine 400-epoch GPU head fits in the
     same job are bit-identical to the reference. Cause = three semantic
     differences in the rewrite (demo-state sampler RNG derivation,
     use_tie_targets hard-coded true vs derived from tie prevalence, cosine
     matrix on CPU NumPy vs CUDA matmul). Fix worker fixrl launched; a
     one-cell cluster check (~3 GPU-h) follows the fix; the full nine-cell
     rerun (22 GPU-h) is the user's call. Ad-hoc cluster gate script
     compare_gate.py silently skips record checks when it cannot infer the
     arm; ad-hoc sbatch lacked set -e. Tracked launch/*.sbatch are fine.
162. 2026-09-03 ~18:10 CDT: new GitHub repo mvrl/geodive (private) is the
     home of the lean code. Pushed: `lean` = geodive_lean e6a2fe1 (orphan
     history, 88 commits, no boundeo ancestry) and `main` = stripped
     submitted tree 6ee8ea7 "Shareable tree from lean e6a2fe1…" (273 files,
     tools/ kept, tests/ = smoke only, no machine paths). Local
     ~/grad/geodive_submitted is now a clone of that main (old boundeo-repo
     worktree removed; its branch ref kept as archive). Camera-ready branch
     and long reruns deferred by the user; readability first.
163. fixrl merged into lean and pushed: the RL pointer rewrite diverged
     from the producer in SEVEN places (the verifier found three; the
     worker found four more: shared cosine matrix for final rank, float32
     feature casts, ordered float64 scaler moments, microbatched validation
     NLL). Unit tests pin derived seeds/sampled states against values
     produced by the original code. Numerical parity with the published
     90,000 records is NOT yet proven on hardware; the staged one-cell
     cluster check (rl_onecell_plan.md, ~3 GPU-h) is deferred by the user.
164. Qualitative tile 15_19945_10867 differs across reference roots (256x256
     JPEG in winner/elite roots, 128x128 PNG in case root). The submitted
     PDFs used first-match over the ordered roots, so the winner-root JPEG
     is what was published. Ruling: keep the ordered-roots precedence as an
     explicit documented rule; intra-root ambiguity is an error; cross-root
     divergence is recorded in the export summary (duplicate_tiles) and
     logged, never silent. Reference bundle untouched. Reference PDF
     digests are the ground truth.
165. 2026-09-03 evening: lean 21f2820 (fixrl, fixbyo, fixdocs merged; extras
     folded into core deps so `uv sync --locked` + `uv run --locked` is the
     whole surface; dead caption pipeline + lmdeploy/rasterio/pyproj
     removed; README map/ToC/method/external-inputs/smoke chain; checkpoint
     size+sha256 in README). main regenerated as b7d6969 "Shareable tree
     from lean 21f2820" (269 files). Gate on lean: 110 modules. Deferred to
     user: naming (arm/ArmSpec/preset/head codenames/tile-node), directory
     moves (B1/B2, A2/A3), tracked-artifact-as-output path (A4).
166. 2026-09-03 late: both cluster jobs ended badly and neither produced a
     verdict. 171429 (RL one-cell) FAILED at 2:21:47 AFTER completing the
     compute: geodive/io.py load_torch_artifact allowlists a single numpy
     dtype class (int64) for the safe torch load, so writing any artifact
     whose payload carries float32 fails the write-then-reread validation.
     An incomplete-allowlist defect that costs a full GPU run to discover.
     Fix worker fixio launched. 171323 (rerank4) TIMEOUT at 08:00:01 with
     only its two opening stage lines; diagnosis delegated (perf defect vs
     under-sized wall clock) before any resubmit.
167. All nine fix branches merged; lean = b8ef9c6, pushed to mvrl/geodive
     branch lean. 543 tests pass; submitted gate now "62 artifacts, 307
     cells, 6 tables, 9 figures, 7 camera-ready flags" with the modules
     token gone (the 600/60 lint moved to tests/unit/test_module_size.py).
     fix1c also froze reference_tables_camera_ready + reference_ledgers and
     deleted the camera-ready allowlists; manifest gained six reference-table
     identity rows, each sha256-identical to its emitted table.
168. Rerank 8h timeout is NOT a batching regression: the identical canonical
     work took 8h01m before, in a 12h allocation. Real finding: MaxSim runs
     at ~0.72 TFLOP/s (~1.2% of H100 peak), host-bandwidth bound, because
     gallery patches are re-read from an 8.27 GB memmap and widened
     fp16->fp32 on CPU per candidate per row. fixmaxsim worker: keep the
     gallery resident on GPU in fp16, bit-identical scores required.
     Resubmit will use --time=14:00:00, PYTHONUNBUFFERED=1, fresh deploy.
169. RL one-cell gate (from the surviving records npz, no rerun):
     rl_pointer_ctrl 5,718/5,718 EXACT (was 183 mismatches) -- the shared
     data/eval path is proven. rl_pointer_bc 244 mismatches (was 419),
     growing with budget, 221 two-directional reach flips, ties ruled out
     at 2.185e-05. Residual is inside BC training or the pointer model;
     diagnosis in flight before any rerun.
170. USER RULINGS: full proposed directory tree AND both vocabulary renames
     (ArmSpec -> ComparisonSpec, descent `arms:` -> `policies:`; the records
     npz `arm` column keeps its name). ONE DEVIATION by me: geodive/reports/
     becomes geodive/publication/, not geodive/paper/, because a
     geodive/paper/ beside the top-level paper/ names two different things
     the same. Brief written (build/fix/fixreorg.md); fires after fixmaxsim
     merges, because the reorg touches nearly every file.

## Rulings on the open owner questions (delegated to the orchestrator, 2026-09-04)

171. The owner delegated every open question in `handoff/owner_questions.md` (Q1 to
     Q47) to the orchestrator with the instruction to reach a shippable state. Decision
     rule applied throughout: (i) frozen numbers, `paper/submitted/` bytes, bundle
     directory names and record identities never change; (ii) anything a first-time
     user would hit as a defect is fixed; (iii) renames land only with compatibility
     aliases and unchanged serialized values, and any resolved-config fixture change is
     additive or a disclosed key rename; (iv) work that needs resources this tree does
     not have (GPU hours, hosting credentials, a runnable ZoomEye server, non-public
     dataset metadata) is recorded as a follow-up with its exact recipe, not attempted
     blind; (v) implementation effort is never the reason to defer.
172. Q1 lineage: stage one only. A code-level lineage map (paper id -> bundle key ->
     producing recipe or declared external source) with a test, and a README table
     checked against it. Manifest role fields are NOT added: they would change
     `paper/submitted/manifest.json`; revisit together with ruling 216 when the bundle
     is re-hosted.
173. Q2 ZoomEye: keep the launcher/config split and document it. No serving-block
     schema change lands while no vLLM runtime is available to run it; the split is
     recorded as a follow-up for the next ZoomEye session.
174. Q3 fit and bootstrap: additive public key `bootstrap_seed: 0` in the descent and
     rerank schemas and in the two comparison presets that bootstrap, replacing the
     literal 0 in code; the two fit schemas stay, with a documented crosswalk and an
     equality test on their defaults. Fixture change additive only.
175. Q4 rerank reference comparison: stays in-run; the typed default of `reference_root`
     becomes `''` (disabled), matching all six shipped recipes, so an omitted key can no
     longer fail a finished run for want of paper references.
176. Q5 bring-your-own-data: the README chain must be a sequence of shipped recipes whose
     output stems and record modes chain end to end, proven by a dry-run chain
     consistency test. `rerank_visited.yaml` gets a shipped producer with a distinct
     output stem (a visited-record router descent recipe) instead of changing any
     existing recipe. The six text image caches are documented as external inputs.
177. Q6 dataset revisions: `dense20k_revision` becomes the resolved public Hub commit
     `48546236010aadd582471478cc48e60a0c7164e7`; `git10m_revision` becomes `null`
     because `dcher95/git10m` is not publicly resolvable. Validation accepts a 40-hex
     commit or `null` and rejects the word `pinned`. `manifests/data.json` records the
     value as given. The fixture changes for those two leaves only.
178. Q7 descent policies: extract a registry/dispatch module (names, hooks, depth-bias
     table) with `geodive/descent/core.py` re-exporting the public names; scores and
     records must stay bitwise identical under the reference suite. Keyed per-policy
     parameters are deferred as a schema change.
179. Q8 text tables: moot (ruling 24). Follow-ups: document `tables_text.yaml` in
     `paper/README.md`; the `rlp_cells` suffix moves out of `geodive/publication/text.py`
     into the typed recipe with its current value.
180. Q9 bound heads: a limited in-tree extension API. Document the exact touch points
     (registry, head class, fit branch, bundle, scorer) and add a round-trip test that
     fits, bundles, restores and scores every registered head on smoke data. Formulas
     and serialized names untouched; no third-party plugin contract.
181. Q10 smoke topology: a separate deep smoke recipe that exposes depth only, default
     unchanged, new output stem; `cache_smoke.yaml` and its outputs stay byte-identical.
182. Q11 comparison presets: one dependency-light metadata registry (name, required
     parameter keys, timed flag, dry-run details) consumed by config validation and
     dispatch; a set-equality test lands first; `run/compare.py` keeps no preset logic.
183. Q12 facades: complete lazy facades for one compatibility cycle. The root package
     exports the record container it documents, `read_instance_metadata` becomes public,
     `image_to_rgb` moves beside the crop code, and importing the evaluation helpers
     must not import Lightning (guarded by an import test).
184. Q13 neutral names: neutral evaluation-set and bound-cache I/O names in neutral
     modules, with the Dense-20K and image-module names kept as re-exports. No path,
     metadata, default or smoke identity changes.
185. Q14 figure constants: distinct names for the display-id mapping and the machine-id
     set; both `FIGURE_ASSETS` exports stay as aliases for one release.
186. Q15 publication roots: the documented camera-ready recipe uses separate submitted
     and camera-ready results roots with an explicit copy of the frozen prerequisites,
     verified to pass. Documentation only; the same-root sequence stays valid.
187. Q16 number custody: current placement plus a written inventory of every printed
     literal (location, value, kind) in `paper/README.md`. Moving them into a versioned
     JSON is deferred because it would add a file to the frozen snapshot.
188. Q17 handoff material: `HANDOFF.md` and `handoff/` stay tracked on `lean` only,
     labeled operator material, stripped from every shipped tree (already tested).
     `handoff/DECISIONS.md` is never deleted.
189. Q18 size limits: the module and function ceilings are enforced over `geodive/`,
     `run/`, `train/`, `paper/` and `tools/`; `tests/` and `handoff/` are excluded; an
     empty allowlist means there are no exceptions.
190. Q19: already ruled (101, 107, 159). Mechanical follow-ups: the restoration
     instructions in `paper/README.md` stop telling readers to commit ignored paths
     (the manifest bytes stay), and the authoring deck is recorded as Overleaf-only with
     its checksum.
191. Q20 figure gate: the READMEs state exactly what `paper/verify.py` certifies for
     figures (frozen inventory and identities, not rendering). Rendered-figure
     certification and the camera-ready M-F3 build are tied to ruling 218. The two
     unresolved provenance rows are listed explicitly as waivers.
192. Q21 shareable self-rebuild: dropped. `tools/make_shareable.py` and its strip list
     stop shipping in published trees, `CLAUDE.md` and the README no longer promise a
     self-rebuild, and a build test asserts that the camera-ready README never names a
     path absent from that tree.
193. Q22 metric primitives: share only the arm-by-budget mask and paired-bootstrap
     primitives; each assembler keeps its schema and tolerance; the reference suite
     guards every published byte.
194. Q23 aggregates: extract the input, decoding and source-resolution layer into a
     module with re-exports; calculations, row order and serialization unchanged.
195. Q24 reference tests: skip when the reference root is unset; fail when a configured
     root lacks a required entry; misapplied markers corrected; one inventory of the
     required bundle entries.
196. Q25 fixtures: `tests/fixtures/README.md` inventory naming, for every frozen
     fixture, the commit that introduced it, the capture command, platform limits and
     whether regeneration is allowed. Fixture bytes unchanged.
197. Q26 config inventory: a dependency-light `tools/` module owns config discovery and
     script classification; the resolved-config test and the freezer import it; the
     freezer stays stripped.
198. Q27 seeds: role-qualified preferred names with compatibility aliases for the fit
     RNG helpers and the comparison provenance field; documented `run_seed` consumers;
     `--seed` exposed on `run/compare.py`. `HeadSpec.seed_label` and every seed that
     affects fitted weights are untouched.
199. Q28 training control: a test asserting exactly the five leaves that may differ
     between `train/config.yaml` and `train/config_heldout_overlap.yaml`.
200. Q29 text knobs: `subset_seed` accepts any non-negative integer and `lora.targets`
     any validated unique suffix set; `encoder.type` and `adapter_names` are documented
     as implementation-fixed. Shipped values unchanged.
201. Q30 selectors: an explicit factory map is authoritative; `zoomsearch` stays the
     public key; class `name` attributes are descriptive only.
202. Q31 `money_*`: code and config keys renamed to traversal-role names; frozen
     filenames and normalized input names untouched; the fixture key rename is disclosed.
203. Q32 figure roots: keys become `unified_results_root`, `crop_results_root`,
     `policy_results_root`, `text_results_root`; values unchanged; disclosed key rename.
204. Q33 `preset`: keep both meanings as documented; `dataset` stays cache-derived.
205. Q34 `run_id`: keep the family ids; documented as coarse stage labels.
206. Q35 `zoomeye_bNN`: keep; one README sentence separates the schedule from the
     MLLM system.
207. Q36 head class names: keep; roles documented.
208. Q37 `s74`: keep; defined once in the run guide.
209. Q38 reference copies: keep both.
210. Q39 hosting: Hugging Face Hub under `mvrl`, a model repository for the checkpoint
     and a dataset repository for the artifact/reference bundle, each cited by pinned
     revision with sizes and SHA-256 in the README; code stays Apache-2.0 and the bundle
     license is stated at upload. The upload needs the owner's credentials, so the README
     keeps its current no-URL statement and the checklist lives in the handoff.
211. Q40 test isolation: an autouse fixture restores Python, NumPy and Torch RNG state
     and the Torch thread count around every test, with tests for the fixture itself.
212. Q41 dependencies: declared core dependencies fail the run when their import fails;
     the skips go.
213. Q42 `head_spec`: early validation against the registered heads plus `image.all`;
     every valid value and the ordered eight-head expansion preserved.
214. Q43 RL residual: documented as a CUDA reproducibility limitation in the run guide
     and the handoff; the deterministic-CUDA protocol with retrain stays an optional
     follow-up with its cost stated.
215. Q44 push: `lean` and `main` are pushed at the end of this session once the merged
     tree passes the full verification.
216. Q45 bundle names: the historical bundle directory names stay because the frozen
     manifest pins them; noted as labels in `paper/README.md`.
217. Q46 canonical rerank rerun: deferred under the owner's readability-first
     reprioritization (ruling 95, HANDOFF item d); the deploy stays ready.
218. Q47 camera-ready branch: not cut until the camera-ready numbers are final.

### Owner rulings on the shipped-tree figure surface

219. Public `main` tree contents: numbers, not figures. The submitted profile ships the
     code and the README plus the numbers path — `paper/tables.py`, `paper/verify.py`,
     `paper/configs/tables.yaml`, `tables_text.yaml`, `verify.yaml`, and the frozen
     tables, ledgers, submitted values and manifest under `paper/submitted/` — so every
     printed number is re-derivable and gated from the tree. It ships no figure surface:
     `paper/figures.py`, `paper/qualitative.py`, `geodive/publication/figures.py`,
     `geodive/publication/renderers/`, `geodive/publication/figure_compare.py`,
     `geodive/publication/figure_config.py`, `paper/configs/figures.yaml`,
     `paper/configs/qualitative.yaml`, `paper/assets/`,
     `paper/submitted/reference_figures/` and `paper/submitted/static_manifest.json` are
     stripped. Figures are not needed to run or use the repository.
220. Camera-ready tree contents: the nine submitted figure PDFs and the figure-rendering
     code and configs ship, so the six code-rendered assets rebuild and the three
     hand-authored ones are present as frozen PDFs. The hand-authoring sources do not
     ship.
221. The hand-authoring source manifest is dropped from every shipped tree. The 58
     entries of `static_manifest.json` — the editable deck, its component images and the
     TikZ sources — are archive-only records of material no shipped tree can use;
     `static_root` and `static_manifest` stop being figure-stage prerequisites, and
     `paper/assets/static/` leaves the repository. The archived sources stay where they
     are archived. `paper/submitted/static_manifest.json` keeps its bytes on `lean`
     because the snapshot is frozen; it is stripped from the shipped trees by 219.
222. The figure stage must run with a results root outside the repository.
     `geodive/publication/figures.py:116` takes `relative_to(REPOSITORY_ROOT)` of a
     reference path that resolves under the results root, so the three copy-through
     assets raise `ValueError` under the documented seeded recipe and the stage cannot
     complete. The recorded provenance value becomes a path expressed relative to the
     root it actually lives under, and a test covers a results root outside the
     repository. Frozen figure records may not change; if the stored value would change,
     the record keeps its current string and only the resolution is fixed.
223. Both profiles must be provable: after the strip, `uv sync --locked` and
     `paper/verify.py` pass inside each built tree, the submitted build's gate certifies
     the numbers with no figure material present, and neither README names a path absent
     from its own tree.

### Owner rulings on the branch topology and the public tree

224. Supersedes 219. The public `main` tree is shareable code and READMEs only. It ships no
     `paper/` directory of any kind — not the scripts, not the configs, not the frozen
     snapshot — no smoke recipes (`run/configs/*_smoke.yaml`, `train/config_smoke.yaml`),
     and no `geodive/publication/`. Numbers are produced by running the stages against the
     published data; rendering the paper's own tables and figures is a separate surface on
     a separate branch. The owner's standard: "just make shareable code and readmes only",
     and figures "are non essential to running and using the repo".
225. So that the submitted tree imports cleanly without it, `geodive/publication` may only
     be reached through a deferred import from a run stage. Two sites hold eager imports
     today: `geodive/rerank/runner.py:19` and `geodive/comparisons/runner.py:12`, both of
     `geodive.publication.numbers_gate`. They become function-level imports, raising a
     clear error only when a recipe actually configures a reference comparison.
226. Supersedes 218. A `camera_ready` branch is cut and carries the extras: the paper
     surface, the figure-rendering code and configs, the nine submitted figure PDFs and the
     smoke recipes. Ruling 220 still governs its figure content, and the hand-authoring
     sources still do not ship anywhere.
227. Shipped READMEs state `uv sync --locked` once and then plain `uv run python ...`. The
     `--locked --no-sync` pair stays in operator and verification recipes, where a silent
     re-resolve would invalidate a gate result; it is noise in reader-facing documentation.
228. Supersedes the session-scoped half of 215. The public remote is pushed continually so
     the owner and collaborators see the working state, rather than once at the end.

229. The `main` README is operational only: what the code is, how to install it, and how to
     run each stage. The paper artifact map — the paper-id to producer-config to output
     tables for M-T, S-T, M-F and S-F, the frozen comparison inputs and the TeX labels —
     moves to the camera-ready branch with the rest of the paper surface. Nothing in the
     `main` README may name a paper id, a `paper/` path or a figure.

## Owner rulings on the runnable recipe set and the independent review's cuts

230. `run/configs/rerank_canonical.yaml` leaves `main` and stays on `camera_ready`. It cannot
     run as shipped: it configures the arms `sizeaware`, `cosine`, `direct_pinball` and
     `oracle`, its adaptive source `run/configs/descent_adaptive_maxsim.yaml` carries only
     `sizeaware` and `direct_pinball`, and `_visited_result` in `geodive/rerank/runner.py`
     raises when any configured arm is absent from a source. It is also not the producer of
     the paper's rerank artifact: the frozen manifest pins `rerank_canonical` to a bundled
     path, and that artifact records one source and the single arm `sizeaware`. No arm list
     and no scientific choice changes to accommodate it.
231. The documented image route on `main` is the chain that actually connects and matches
     the paper's artifact shape: `cache_image` and `cache_patches`, then `descent_router`,
     then `descent_router_visited`, which reuses `descent/router_all_arms.heads.pt` and
     emits CSR visits, then `rerank_visited`. `fit_image.yaml` is a standalone head export,
     not a prerequisite of that chain, and the README says so rather than implying an order.
232. The independent review's cuts are taken: the closed joint-bound training path with its
     placeholder descendant batches, the historical report adapters `systems.py` and
     `adapter_overlap.py`, the synthetic-depth experiment, the smoke implementations behind
     the already-removed smoke recipes, and the pointer's unread critic head. Each moves to
     `camera_ready` rather than being deleted outright. Compatibility names, old checkpoint
     decoding and every serialized value are preserved, and the critic is removed by taking
     a logits-only route rather than dropping the parameter module, so that the random
     stream and the serialized state keys are unchanged. Every cut is gated on both gate
     profiles printing their baseline lines and on the full suite passing.

# GeoDIVE owner decisions

Source: the 42 owner questions of `review_synthesis.md`, each re-checked against `DECISIONS.md`, `HANDOFF.md` and the tree after the mechanical fix chain (`a39034b`), then ranked by impact on a clear, intuitive, shareable tree. Each entry names its options with the recommended one first and states what the tree does if the question is never answered. Section numbering (Q1 to Q42) follows the synthesis so the two documents cross-reference; Q43 to Q47 come from the handoff itself.

Of the 42 questions in the review synthesis, 40 are open, 1 is already ruled, 0 were resolved by fix commits, and 1 is moot.

## Open decisions

### Naming and vocabulary

**Q13. Neutral evaluation-set and bound-cache I/O names [medium]**
`Dense20KEvalSet`, `build_dense20k_evalset` and `geodive.cache.image.load_bound_cache` serve any dataset directory and text caches, not only Dense-20K images. Options: new neutral modules with compatibility re-exports from the old homes, no path or metadata change (recommended); neutral aliases inside the existing modules; keep the names and document their origin only.
If unanswered: custom datasets are built through `build_dense20k_evalset` and text caches are written by the image module. Safe; naming confusion only.

**Q27. Role-qualified seed names [medium]**
`seed_fit` and `fit_seed` in geodive/rng.py differ only in word order, and `seed_label` is a seed stream in HeadSpec but a provenance description in ComparisonSpec. Options: add `reset_fit_rngs` and `randomness_source` with compatibility aliases, document which stages read `run_seed`, expose `--seed` on run/compare.py (recommended); document only; rename everywhere now. `HeadSpec.seed_label` stays untouched in every option.
If unanswered: all names stay, `run_seed` consumers stay undocumented beyond the cache sentence, and run/compare.py cannot override the ZoomEye seed. Safe for numbers.

**Q33. Descent and rerank `preset` label semantics [medium]**
`preset` selects registered code in `compare_*.yaml` but is an unvalidated label copied into output metadata in the eighteen descent and rerank recipes; `dataset` now comes from cache metadata. Options: keep both meanings with the merged README documentation (recommended); rename the descent and rerank key to `run_label` in a versioned config migration; register descent presets so typos fail early.
If unanswered: a mistyped descent preset flows silently into output metadata. Safe for numbers and bytes.

**Q35. `zoomeye_bNN` policy names beside the ZoomEye MLLM presets [medium]**
Descent policies `zoomeye_b00`..`zoomeye_b10` apply the cited ZoomEye depth schedule blended with the direct bound; the MLLM comparison presets are `zoomeye.llava_caption_first_tiles4` and `zoomeye.qwen3_caption_first_tiles4`. Options: keep the names and add one README sentence distinguishing schedule from system (recommended); add clearer aliases for new configs; rename the policies, which changes frozen artifacts.
If unanswered: both names stay with no README sentence separating them. Safe for frozen artifacts; ambiguous on first contact.

**Q14. Two exported `FIGURE_ASSETS` constants [low]**
`FIGURE_ASSETS` is exported twice: a display-id to filename dict in geodive/publication/assets.py and a lowercase machine-id set in geodive/publication/figure_config.py. Options: give each a distinct name and keep both `FIGURE_ASSETS` aliases for one release (recommended); rename and drop the aliases now; replace both with one typed registry.
If unanswered: both modules keep exporting the name with different types. Safe; only an importer choosing the wrong module is surprised.

**Q31. The `money_*` figure jargon [low]**
S-F4 keeps the lab word `money` in four paper/configs/figures.yaml keys, the renderer money_traversal.py and the output name money_traversal.pdf. Options: rename only code and config keys, leaving frozen s_f4_money_traversal.json and s_f4.pdf untouched (recommended); keep everything and add one explanatory sentence to paper/README.md; rename everything including frozen filenames.
If unanswered: the codename persists with the merged README table as its only explanation. Safe; no bytes or behaviour change.

**Q32. Figure input root key names [low]**
In paper/configs/figures.yaml the figure input roots are named `unified`, `crop`, `policy` and `text`, though `crop` means query cropping elsewhere in the code. Options: rename to `unified_results_root`, `crop_results_root`, `policy_results_root` and `text_results_root` with directory values unchanged, since frozen manifest paths pin the text directory (recommended); keep the keys and rely on the merged docstring; semantic role names such as `router` or `baseline`.
If unanswered: the four keys stay with the docstring as the only explanation. Safe; momentary confusion of `crop` with query cropping.

**Q34. Shared comparison `run_id` [low]**
All fifteen image `compare_*.yaml` recipes share `run_id: compare-mechanisms` and the text lane shares `compare-text`, matching how seven descent recipes share `descent-image`; each summary also carries a unique `preset` and output stem. Options: keep the family id and document it as a coarse stage label in run/README.md (recommended); give each recipe a distinct `run_id`; derive `run_id` from `preset`.
If unanswered: the family ids stay, consistent with every other stage. Safe; artifacts remain distinguishable by preset and output stem.

**Q36. `M1cModule` and `RungModule` codenames [low]**
Bound-head classes `M1cModule` and `RungModule` in geodive/bounds/heads.py are lab codenames whose `__name__` is serialized into bundle `head_specs`. Options: keep the class names with the expanded merged docstrings (recommended); add descriptive aliases while bundles keep emitting the historical names; rename the classes, changing saved bundle metadata and public imports.
If unanswered: the classes and their bundle metadata stay as they are. Safe; no bundle, API or number change.

**Q37. The `s74` filename suffix [low]**
`s74` marks the 74-site text subset in eight run/configs filenames, the `otm.text_s74`, `rl_pointer.text_s74` and `text.adaptive_s74` presets, and frozen bundle artifact names; run/README.md:46 now defines it. Options: keep `s74` as is (recommended); add long-name alias recipes beside the existing ones; rename files, presets and outputs to spell out the subset.
If unanswered: `s74` stays everywhere, defined once in the run guide. Safe; paths and identities stay byte-stable.

### Tracked material and repository hygiene

**Q17. Tracking of HANDOFF.md and handoff/ [medium]**
HANDOFF.md and handoff/ hold rulings, review reports, cluster scripts and a codex launcher with a session path; they are tracked on the pushed `lean` branch and exempted from the machine-path test. Options: move them to a private archive and fold durable rules into CLAUDE.md and paper/README.md (recommended); keep and scrub identities and stale claims; keep as labeled non-executable history.
If unanswered: they stay tracked on `lean`, stripped from both shareable trees, exempt from the test. Safe for the shared trees; stale machine-specific material stays on the pushed branch, and handoff/DECISIONS.md must be archived, never deleted.

**Q38. Byte-identical submitted reference copies [low]**
paper/submitted/tables and ledgers are byte-identical to reference_tables and reference_ledgers, while the camera-ready references differ; paper/README.md:43 explains why. Options: keep both copies as generated-versus-reference roles (recommended); deduplicate the submitted copies under a new verifier reference-root contract; content-address the references through the manifest.
If unanswered: both copies stay and paper/verify.py compares generated against reference. Safe; the camera-ready profile already relies on this split.

### Release, hosting and provenance

**Q39. Hosting, versioning, checksum and license for the checkpoint and bundle [high]**
README.md:94-99 says the 1.2 GB checkpoint `cropmid_final.sanitized.ckpt` and the artifact/reference bundle are not hosted publicly yet. Where should they live and under which license? Options: an immutable versioned archive with sizes and sha256, optionally mirrored on Hugging Face Hub under mvrl (recommended); Hugging Face Hub only with pinned revisions; archive and hub as co-equal channels.
If unanswered: README keeps "request it from the authors"; the bundle has no size, hash or license. Honest, but no paper number can be reproduced from the repository alone and the camera-ready build stays blocked.

**Q21. Shareable-tree self-rebuild and camera-ready staging [high]**
Must a published tree rebuild another shareable tree, and who stages camera-ready artifacts and prose? The shipped tools/make_shareable.py fails on its first strip entry. Options: validated self-rebuild from a source whose camera-ready artifacts exist, built into a temporary destination, profile-aware paper/README.md (recommended); strip the tool and its promise from shipped trees; a builder accepting external roots and building profile artifacts.
If unanswered: the submitted tree ships a builder that fails beside a comment promising self-rebuild, and a camera-ready build ships prose naming deleted configs. Harmless to frozen numbers; not safe for the camera-ready release.

**Q1. Authoritative publication lineage map [medium]**
Where is the paper-id to bundle-input to producing-recipe lineage authoritative? Options: a tested table in paper/README.md now, then a ruled rebuild of paper/submitted/manifest.json adding generated_by, copied_from, validated_by and frozen_reference roles (recommended); the tested README table only, manifest unchanged; the role manifest plus adapters converting current run summaries to the legacy bundle schemas.
If unanswered: the manifest keeps its hard-coded producer dict, README prose is the only lineage map and can drift from code again. Safe for every number and both gate profiles.

**Q6. Dataset revisions recorded as the word `pinned` [medium]**
run/configs/data_validate.yaml records both dataset revisions as the word `pinned`, which loading never uses and manifests/data.json copies verbatim. Options: supply the immutable Hugging Face commit hashes for the two datasets and validate their format (recommended); record null plus an explicit unpinned status now; keep human-readable tags. If hashes, please supply both.
If unanswered: `pinned` stays as the recorded revision and in the resolved-config fixture. Safe for every stage and number; misleading as provenance because it asserts a pin without naming one.

### Publication gate and profiles

**Q4. Rerank paper-reference comparison: in-run or separate gate [medium]**
Where does rerank paper-reference comparison belong? Options: a separate post-run gate, with `reference_root` defaulting to '' and a compatibility path for recipes that set it (recommended); keep it in-run but default `reference_root` to '' like all six shipped recipes; keep the in-run gate and today's `data:references/rerank` default, documenting the bundle layout.
If unanswered: a new recipe that omits `reference_root` runs the full compute, then exits non-zero with status fail when the paper references are absent. Safe for numbers; a late-failure trap for new recipes.

**Q15. Publication profile results roots [medium]**
The camera-ready build reuses one temporary results root seeded from paper/submitted, running tables.yaml then tables_camera_ready.yaml with `--overwrite`. Options: separate submitted and camera-ready results roots with an explicit copy of the frozen prerequisites (recommended); keep the documented same-root `--overwrite` sequence; add an immutable reference root separate from generated outputs, a public config change.
If unanswered: the documented same-root sequence stays and both gates pass. Safe; camera-ready outputs replace submitted outputs in that root and frozen inputs live under a generated directory.

**Q16. Custody schema for printed numbers [medium]**
Printed numbers live in four places: recomputed from bundle inputs, frozen in paper/submitted/submitted_values, hard-coded in geodive/publication/tables.py, provenance.py and numbers_gate/profiles.py, and `costs` in paper/configs/tables.yaml. Options: versioned reference JSON tagging each cell recomputed, frozen, definitional or gate-only, renderers formatting-only, rendered bytes preserved (recommended); current placement plus a written inventory; literals into experiment YAML, which conflicts with ruling 15.
If unanswered: the mixed placement stays. Numerically safe because rendered bytes are frozen and gated, but the contract's own rule against result claims in code stays violated.

**Q20. What paper/verify.py certifies for figures [medium]**
Should paper/verify.py certify more than nine frozen PDFs? Options: a profile-specific hybrid, where submitted keeps inventory plus documented provenance waivers and camera-ready requires rendered figures with figure_manifest.json, a nine_cell M-F3 build and zero unresolved provenance rows (recommended); inventory-only renamed `frozen_figure_inventory` with structured waivers in both profiles; a full rendered-figure gate in both profiles.
If unanswered: the gate passes by counting nine PDFs, the camera-ready M-F3 change stays a flag with no recipe or reference, and two unresolved provenance rows pass silently. Safe for frozen numbers; the READMEs claim more than runs.

**Q23. Extraction boundary for geodive/publication/aggregates.py [low]**
geodive/publication/aggregates.py is 559 of 600 lines and mixes shared loaders with thirteen table builders. Which layer moves out? Options: extract `load_json`, `load_records`, decoding and source-path resolution to a small input module with compatibility re-exports (recommended); split the builders into per-table modules; raise or waive the 600-line ceiling for this file.
If unanswered: the module stays at 559 lines and the next addition forces an unplanned split. Safe for frozen numbers.

### Configuration schema and extension surfaces

**Q5. The bring-your-own-data chain README.md promises [high]**
Which complete bring-your-own-data chain does README.md promise? The current four-recipe chain fails at its rerank step. Options: a fixed-only starter of cache_image, cache_patches, descent_budget_sweep and rerank_canonical with `adaptive_records: ''`, plus a new descent_router_visited.yaml, text image caches documented as external (recommended); the full adaptive chain plus six new text image-cache recipes; keep the recipes and only document the missing prerequisites.
If unanswered: the README's fourth step fails, rerank_visited.yaml has no shipped producer, and the text lane depends on six image caches the tree cannot build. Published numbers unaffected; not safe for the usability goal.

**Q2. One ZoomEye serving contract [medium]**
How should ZoomEye model identity, server arguments, endpoint, fixed values and the 50-query cohort be represented? Options: one typed YAML serving block read by launch/zoomeye.sbatch and the client, a per-job port, `query_limit: 50`, `api_key` rejected in YAML (recommended); one Python descriptor consumed by both; keep today's config.py, sbatch and YAML split and document it.
If unanswered: identity literals must agree by hand across config.py and the sbatch, port 8000 is fixed, and a YAML `api_key` is silently ignored. Safe for published numbers; the exposure is drift or a port collision.

**Q3. Fit schemas and the bootstrap seed [medium]**
Fit and bootstrap schema. Options: add `bootstrap_seed: 0` to the descent and rerank schemas and the tdm.paper and adapter_overlap.paper presets, keep the two fit schemas with a documented crosswalk and an equality test (recommended); documentation and crosswalk only, the seed stays an implicit literal 0; one versioned fit and bootstrap block for both stages, changing stored config identities and fixtures.
If unanswered: two fit schemas with duplicated defaults remain and the bootstrap seed stays a literal 0 in code. Safe; the gap is provenance and clarity, not correctness.

**Q7. Descent policy registry and the core.py size limit [medium]**
geodive/descent/core.py is 597 of 600 lines, and policy names, hooks and the `zoomeye_bNN` bias live in four places. Options: extract a policy registry and dispatch module now with bitwise-identical scores, then add keyed per-policy parameters in a later schema change (recommended); add keyed parameters now; only centralize names and add load-time checks.
If unanswered: the first added policy fails the module-size test and needs edits at four sites. Safe for paper numbers; unsafe for anyone extending descent.

**Q9. Bound-head extension surface [medium]**
HeadSpec describes heads, but fit.py, heads.py, bundle.py and descent/core.py branch on concrete classes, so a new head needs four edits. Options: a limited in-tree extension API documenting those touch points, formulas untouched (recommended); a declared closed registry; a versioned third-party plugin contract with round-trip and bitwise tests.
If unanswered: an unregistered head falls to the generic branch in fit.py or raises TypeError in HeadScorer, and write_head_bundle rejects its arm name. Safe for shipped heads; misleading for extenders.

**Q11. One comparison-preset registry [medium]**
Comparison presets are registered in `_REQUIRED` and `_TIMED_PRESETS` in comparisons/config.py, in `COMPARISON_SPECS` in comparisons/__init__.py, plus rl_pointer dry-run details in run/compare.py, with no test tying them. Options: one dependency-light metadata registry feeding validation and dispatch, set-equality test first (recommended); two registries plus that test; leave dispatch details in run/compare.py.
If unanswered: a preset added to one registry but not the other fails at config load or at dispatch. Safe for numbers; drift is possible but not silent.

**Q12. Package facades and helper ownership [medium]**
geodive/__init__.py exports `CanonicalRecord`, a compatibility view rather than `CanonicalRecords`; importing geodive.data loads Lightning; data/runner.py imports the private `_read_metadata`. Options: complete lazy facades for one compatibility cycle, publish `_read_metadata` under a public name, move `image_to_rgb` into geodive/data/crops.py (recommended); submodule-only API with deprecations; status quo plus the helper fix.
If unanswered: the root facade advertises the wrong record type and evaluation imports pay the Lightning cost. Safe for numbers; every shipped script imports submodules and works.

**Q29. Fixed-value text config keys [medium]**
Four text and export keys accept exactly one value via equality checks in geodive/text_config.py and geodive/adapter/config.py. Options: relax `subset_seed` to any non-negative integer and `lora.targets` to validated unique suffixes, shipped values unchanged, documenting `encoder.type` and `adapter_names` as implementation-fixed (recommended); keep all equality checks and label them fixed; move the fixed choices into code. Does ruling 89 permit a `subset_seed` knob?
If unanswered: any other `subset_seed` or LoRA target set raises ConfigError. Safe for numbers and consistent with ruling 89; the YAML misrepresents what is configurable.

**Q42. Early validation of `head_spec` [medium]**
`head_spec` in geodive/bounds/config.py accepts one registered head or the `image.all` group; an invalid value passes loading and dry-run, then fails after cache load with an error that omits `image.all`. Options: early validation against registered heads plus `image.all`, keeping all values and the eight-head order (recommended); document only; migrate to `heads: [...]`.
If unanswered: a misspelled head loads the cache first and fails late with a misleading error. Safe for artifacts and frozen configs; weak diagnostics.

**Q10. Deeper offline smoke topology [low]**
The only offline data is the depth-1 smoke forest: six sites, each one parent with four children. Options: add a separate deep smoke recipe exposing only depth under a new output stem, keeping cache_smoke.yaml byte-identical (recommended); keep depth 1 only; replace the existing smoke topology.
If unanswered: the smoke chain stays depth 1 and byte-stable; depth-conditioned extensions cannot run end to end without the private bundle. Safe.

**Q22. Centralizing metric masks, bootstrap cells and tolerances [low]**
How far should the arm-by-budget metric table, paired-bootstrap cell and budget-matching tolerance be unified across geodive/descent/core.py, geodive/rerank/core.py, geodive/comparisons/spec.py and geodive/publication/aggregates.py? Options: share only the mask and paired-bootstrap primitives, keeping each assembler and its existing 1e-9 or 1e-8 tolerance (recommended); one summarizer and one tolerance; no refactor.
If unanswered: three table assemblers, two paired-cell implementations and two tolerances remain. Safe; every published byte stays reproducible.

**Q30. Mechanism selector registration [low]**
What defines the mechanism selector strings `attention_sampling`, `greedy_path`, `levelsync_topk` and `zoomsearch` in geodive/comparisons/mechanisms.py? Options: an explicit factory map keeping `zoomsearch` as the public key with the class label `zoomsearch_transplant` descriptive only (recommended); make the unread class `name` attributes in geodive/descent/search.py authoritative, replacing `zoomsearch`; delete the unused `name` attributes.
If unanswered: the if/elif chain stays authoritative and the `name` attributes stay unread. Safe.

### Tests and tooling

**Q24. Reference-test markers and incomplete bundles [medium]**
When GEODIVE_REFERENCE_ROOT is configured but an artifact is missing, should reference tests skip or fail? Today most sites skip and tests/unit/test_figures.py fails. Options: skip when the root is unset, fail when a configured root lacks a required entry, and correct the misapplied markers (recommended); keep skipping every missing artifact; always require the complete bundle.
If unanswered: an incomplete configured bundle skips at most sites and fails at a few, so a partial bundle can pass unnoticed. Safe for frozen numbers; the full-suite claim is weakened.

**Q25. Source and regeneration policy for frozen fixtures [medium]**
Which policy governs the 17 frozen fixtures under tests/fixtures/ and the inline digest in tests/unit/test_mechanisms.py? Options: a tests/fixtures/README.md inventory naming source revision, capture command, platform limits and fixtures with no regeneration path, bytes unchanged (recommended); metadata embedded inside each fixture file; selected fixtures declared immutable, owner-replacement only. Please supply the historical source revisions.
If unanswered: fixture bytes stay frozen and only resolved_configs.json has a documented regeneration command. Safe today; the source revisions exist only with the owner and are lost if not recorded.

**Q26. Ownership of config discovery and script classification [medium]**
Who owns config discovery and the config-to-script classification that tools/freeze_resolved_configs.py imports from tests/unit/test_resolved_configs.py? Options: one dependency-light development helper consumed by the freezer and the resolved-config test, leaving tests/smoke/test_cli.py and tests/unit/test_shareable.py independent (recommended); make the freezer export it to the tests; keep the test-owned mapping and backward import.
If unanswered: the freezer keeps importing from a test module, stays stripped from shareable trees, and the duplicate maps remain. Safe for numbers; a maintenance hazard.

**Q41. Broken core dependencies: fail or skip [medium]**
pyproject.toml declares open-clip-torch, aiohttp and matplotlib as core dependencies, yet tests/smoke/test_cli.py, tests/unit/test_figures.py, tests/unit/test_qualitative.py and tests/smoke/test_environment.py still skip when imports fail. Options: fail on import (recommended); keep skips plus a strict summary gate; move them back to optional extras.
If unanswered: a broken core dependency turns three test modules and the environment probe into skips and the run reports success. Artifacts unaffected; not safe as a gate signal.

**Q18. Scope of the module and function size limits [low]**
CLAUDE.md states the 600-line module and 60-line function ceilings without qualification, but tests/unit/test_module_size.py checks only geodive/. Options: extend the test to run/, train/, paper/ and tools/, excluding tests/ and handoff/, and state that an empty allowlist means no exceptions (recommended); qualify the contract to geodive/ only; enforce repository-wide including tests.
If unanswered: the contract claims a repository-wide rule the test does not check. Safe today; nothing outside geodive/ breaches either ceiling.

**Q28. Guarding the held-out training control [low]**
Should the tree guard the relationship between train/config.yaml and train/config_heldout_overlap.yaml beyond the frozen resolved-config fixture? Options: a test asserting exactly five leaves differ, run_id, output, profile, instances.spatial_split and instances.spatial_split_key, reusing the differing-leaf helper commit a39034b added for paper configs (recommended); a YAML overlay or inheritance scheme; leave the files independent with the README description only.
If unanswered: both YAMLs stay independent and frozen by the resolved-config fixture. Safe; only a deliberate edit plus fixture regeneration could let them drift.

**Q40. Isolation of leaked thread and RNG state in tests [low]**
Tests mutate process-global state without restoring it: `torch.set_num_threads(4)` in tests/unit/test_otm.py and bare `torch.manual_seed` in six modules, while tests/unit/test_fit.py restores locally. Options: an autouse conftest fixture that snapshots and restores RNG and thread state around every test (recommended); try/finally only in the mutating tests; refactor tests to local generators.
If unanswered: after the first OTM reference test the thread count stays at 4 and RNG state carries over in collection order. Safe for artifacts; order-dependent test behaviour remains possible.

## Already ruled or moot

| Q | Title | Status | Evidence |
|---|---|---|---|
| Q8 | Text-table config: camera-ready-only or a verified submitted profile | moot | Ruling 24 records 4,522 text queries; the 4,000 figure exists only as a prose flag in geodive/publication/provenance.py:66-67, and no 4,000-query artifact exists under paper/submitted. paper/configs/tables_text.yaml:8 already carries `expected_queries: 4522`, and rulings 26 and 38 keep the rlp_text stage. Nothing is left to choose. Owner-independent follow-up: document tables_text.yaml in paper/README.md and move the `rlp_cells` suffix out of geodive/publication/text.py:144. |
| Q19 | Archive and tracking policy for oversized editable figure sources | already_ruled | Rulings 101, 107 and 159: sources stay outside the tree, gitignored, with a sha256 ledger in paper/submitted/static_manifest.json; .gitignore:24-31 and geodive/publication/figures.py:74-82 implement it. Two mechanical gaps remain for a follow-up, not a new ruling: the manifest note tells restorers to commit paths .gitignore forbids, and the 139 MB deck `boundeo_figures_autosaved.pptx` has no immutable archive locator, only the Overleaf project. Recommended: add the deck to the static-sources archive tag, or record it as Overleaf-only with its sha256. |

## Decisions outside the review synthesis

**Q43. RL pointer residual [high].** The one-cell rerun of the behaviour-cloned pointer differs from the published records in 244 of 5,718 rows; the diagnosis shows the lean port is not at fault and the residual comes from the CUDA training path that neither implementation pins. Options: document it as a CUDA reproducibility limitation in `run/README.md` and the handoff (recommended; no compute); or adopt a deterministic-CUDA protocol (deterministic algorithms, TF32 off, fixed dropout streams) in the lean trainer and rerun the settling test on one GPU, then the nine cells if it settles (about 22 GPU-hours). If unanswered: the residual stays documented only in `handoff/`, which is stripped from `main`.

**Q44. Push authorization [high].** Local `lean` is ten commits ahead of `mvrl/geodive` `lean`, and the regenerated `main` sits only in the local clone. Options: push both now (recommended once you have read the questions; nothing else blocks); push `lean` only; hold. If unanswered: collaborators keep seeing the stale trees.

**Q45. Bundle path names in public configs [medium].** `paper/configs/*.yaml` and the frozen `paper/submitted/manifest.json` carry bundle paths such as `text_probe_dan`, `unified_2026-08-28`, and `crop_v3`, which contain a person's name and a date. Options: keep them, since the manifest is frozen and the bundle is laid out that way (recommended until the bundle is re-hosted); or rename the bundle directories and regenerate the manifest under a disclosed ruling, which changes snapshot bytes. If unanswered: the names ship in `main` as they are today.

**Q46. Canonical rerank rerun [medium].** The canonical rerank has never completed on the lean code; the prepared deploy in `handoff/cluster_scripts/` needs about eight GPU-hours. Options: run it now that the code state is final (recommended if a GPU slot is free; it is the last stage without a lean-code reproduction); or defer until after the release. If unanswered: the rerank row remains reproduced only by the original implementation.

**Q47. Camera-ready branch [low].** Both gate profiles pass, but the camera-ready tree was never cut. Options: cut it from the same lean commit with the documented recipe (recommended when the camera-ready numbers are final); or keep two branches only. If unanswered: only `main` and `lean` exist.

# Mechanical fix chain after the cold review

Four sequential codex workers implemented the 38 owner-independent findings of
`handoff/review_synthesis.md` (group A) on top of `a35809c`, one brief each, in
the order the synthesis required. No behaviour, scientific number, parsed config
value, public identifier, artifact name, or byte under `paper/submitted/` changed.
Each commit was verified independently after the worker finished (fast suite,
both gate profiles, both shareable builds, the gate inside the submitted build,
and a byte comparison of the tracked snapshot).

| Commit | Brief | What changed |
|---|---|---|
| `5d96c5d` | reader contracts (29 findings) | Docstrings, YAML comments and README prose only: glossary and artifact-id legend in the root README, path-base and namespace tables plus a focused config reference in `paper/README.md` and `run/README.md`, smoke-chain output checklist, empty/null sentinel table, preset-token role table, the unsupported `loss.bound.enabled` path, quadtree-root fold wording, `--seed` help text. 14 YAML files parse identically. |
| `4c27ff0` | runtime vocabulary (4 findings) | `budget_percent_to_cap` (alias `budget_fraction_to_cap` kept), `OBJECT_SIZE_BUCKETS` (alias `POLICY_SIZE_BUCKETS` kept, serialized axis value unchanged), cache runner parameter `write_mode`, unit comments on the four budget lists, four alias tests. |
| `56e1b7a` | configuration contracts (3 findings) | Descent `query_limit` becomes a validated public key (default `null`, reaches the runner options that already had it); the five adaptive-only keys move from nine fixed-mode recipes into the typed defaults; `descent_router.yaml` and `fit_image.yaml` state their defaults explicitly; fixture gains `query_limit: null` and nothing else; freezer output ordering made explicit. |
| `a39034b` | test isolation (2 findings) | The untracked-file leak test works on a shared clone instead of writing into the real checkout; a test pins the exact raw differences between the submitted and camera-ready publication configs. |

Verification of the merged tree `a39034b`:

- fast suite 561 passed / 42 skipped (548 / 42 before; the thirteen new tests are the alias, `query_limit`, profile-difference and isolation tests above);
- full reference suite: **602 passed / 1 skipped** at `a39034b`;
- submitted gate `62 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags`;
- camera-ready gate `154 artifacts, 307 cells, 6 tables, 9 figures, 7 camera-ready flags`;
- all 70 tracked snapshot files byte-identical to their pre-reorg hashes;
- both shareable profiles build (283 files in the submitted tree); the submitted build passes its own seeded gate after `uv sync --locked`.

The 57 owner-decision findings (group B) were not implemented. They are the
numbered questions in `handoff/owner_questions.md`, with the synthesis entry for
each in `handoff/review_synthesis.md`. The 45 rejected findings and the 58
unverified polish leads are listed in the synthesis as well.

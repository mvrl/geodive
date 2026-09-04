# Fix worker: the layout reorganization and the two vocabulary renames

The user chose the reviewer's full proposed tree plus both renames. Read
first, in full: handoff/ (copied from the now-gone session scratchpad)/review/cold_structure.md (its "Proposed tree" section
is the specification; its findings A2, A3, A4, B1, B2, B3, B5, C1, C2 are the
rationale).

This is a MECHANICAL change. No behaviour, no numbers, no written bytes may
change. If any step would alter a result, stop and report instead.

## 1. Move each config module into its package (finding B1)
Currently `geodive/` holds a flat pile of `*_config.py` beside the packages
they configure. Move each into its package as `config.py`:
  cache_config.py      -> cache/config.py
  fit_config.py        -> bounds/config.py
  train_config.py      -> adapter/config.py
  compare_config.py    -> comparisons/config.py
  qualitative_config.py-> qualitative/config.py
  report_config.py     -> reports/config.py   (then reports/ is renamed, step 3)
  figure_config.py     -> reports/figure_config.py (or reports/config_figures.py;
                          pick one and say why)
  text_config.py       -> whichever package owns it; if it spans packages, leave
                          it at the root and say so
  descent_config.py, rerank_config.py -> handled by step 2
Keep `geodive/config.py` (the shared loader) at the root.

## 2. Make descent and rerank packages (finding B2)
  geodive/descent/  __init__.py  core.py (was descent.py)  search.py
                    config.py (was descent_config.py)  runner.py (was descent_runner.py)
  geodive/rerank/   __init__.py  core.py (was rerank.py)  maxsim.py
                    config.py (was rerank_config.py)  runner.py (was rerank_runner.py)
Preserve every public name. `from geodive.descent import ...` must keep working
for every name it exposes today; re-export in `__init__.py`.

## 3. Rename directories (findings A2, A3, B3, A4)
  eval/                  -> run/          (it caches, fits, descends, reranks and compares)
  geodive/reports/       -> geodive/publication/   NOT geodive/paper/: a
                           geodive/paper/ beside the top-level paper/ would name
                           two different things the same. Use `publication`.
  paper/artifacts/       -> paper/submitted/       (finding A4: the tracked
                           snapshot must not also be a valid output path)
  envs/zoomeye/          -> zoomeye_runtime/ if envs/ genuinely mixes two
                           concerns (finding A3); if it does not, leave envs/
                           alone and say why.
For paper/artifacts -> paper/submitted you must update every reference: the
paper configs' output and reference paths, the manifest and provenance path
strings, the strip list, the static-source ledger, READMEs, and every test.
The FILE CONTENTS under that directory must not change; only the path.

## 4. The two vocabulary renames (findings C1, C2)
- `ArmSpec` -> `ComparisonSpec`, and every identifier and docstring that calls a
  comparison spec an "arm". Do not rename the `arm`/`arms` COLUMNS inside
  published records npz files; those are written data.
- The descent config key `arms:` -> `policies:`, in the dataclass, the shipped
  YAMLs and every consumer. Regenerate the resolved-config fixture afterwards
  and list every changed value; the only permitted change is the key name.
- Where a variable named `arm` refers to a records column, leave it; where it
  refers to a comparison or a policy, rename it to match. State the rule you
  applied.

## 5. Consequences you must handle
- Every import updated; `uv run --locked --no-sync python -c "import geodive"`
  must succeed, and no module may import a name that no longer exists.
- The three verify configs name `source_root: geodive` and the gate records a
  source-tree digest. Re-baseline whatever the gate records, and say exactly
  what you re-baselined and why that is not a weakening.
- `tools/shareable_strip.txt` names individual paths; update every moved one.
- Update every README, docstring and comment that names a moved path. The root
  README's layout map and the paper-id map must be correct afterwards.
- Update `launch/*.sbatch` and anything under `launch/` that names `eval/`.

## Where you work
- Worktree: /Users/hamzaiqbal/grad/geodive_lean_fixreorg (branch
  geodive_lean_fixreorg). Work ONLY here. `uv sync --locked` once, then always
  `uv run --locked --no-sync ...`. Never uv pip / pip install.
- Never touch other worktrees, /Users/hamzaiqbal/grad/boundeo_dan (read-only),
  or any cluster. Do not copy the repository (disk is tight). Do not commit,
  tag or push.
- Use `git mv` so history follows the files.
- House error form `field: expected X, got Y`; modules <=600 lines, functions
  <=60 lines.

## Verify, and report in handoff/ (copied from the now-gone session scratchpad)/build/fix/fixreorg_report.md
1. `uv run --locked --no-sync pytest -q -p no:randomly` -> counts, 0 failures.
   The count must not drop; if a test moved, say where.
2. With GEODIVE_REFERENCE_ROOT=/Users/hamzaiqbal/grad/boundeo_dan
   GEODIVE_TEXT_REFERENCE_ROOT=/Users/hamzaiqbal/grad/boundeo_dan/results_pull/text_probe_dan
   the FULL suite -> 0 failures.
3. Both publication gate profiles pass (camera-ready per the recipe in
   handoff/ (copied from the now-gone session scratchpad)/build/step16_report.md). Quote both summary lines.
4. Every file under the renamed paper/submitted/ is byte-identical to what was
   under paper/artifacts/ before: prove it with a sha256 comparison of the two
   listings, and paste the count.
5. `uv run --locked --no-sync python tools/make_shareable.py <scratch dir under
   handoff/ (copied from the now-gone session scratchpad)/build>` succeeds; inside it `uv sync --locked` and the gate pass;
   then delete the scratch dir and its .venv.
6. Dry-run every config of all 11 scripts; report the count (63 today).
7. The CPU smoke chain passes.
8. A table of every path that moved, old -> new; the resolved-config fixture
   diff; and the final `git diff --stat` (note that git shows renames).

# Diagnosis: Slurm 171323 `geodive_rerank4` TIMEOUT (2026-09-03)

Read-only investigation. Cluster reached only via `ssh -o BatchMode=yes tgi`.
Nothing submitted, cancelled, or modified.

## Verdict in one line

The job did not hang and did not hit a performance regression from
`visited_batch 32`. It was given an **8-hour wall clock for a stage that is
documented on this exact hardware and these exact inputs to take 8 h 01 m 56 s**,
followed by four more stages. It could not have finished.

---

## 1. Where it stopped

### What the logs say

`/projects/bdbk/hiqbal/geodive_lean_final_src/slurm_logs/rerank_final4.171323.out`
(the only log; there is no `.err` — the sbatch uses `#SBATCH --output` alone):

```
The following have been reloaded with a version change:
  1) cuda/11.8.0 => cuda/12.8.1
=== rerank_final4 on /projects/bdbk/hiqbal/geodive_lean_final_src commit ac39896 Thu Sep  3 12:44:03 CDT 2026
GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-c1e940ae-fa1e-e6bb-1b15-639884ef1485)
=== rerank canonical (batched, visited_batch 32) Thu Sep  3 12:44:03 CDT 2026
[2026-09-03T20:44:05.026] error: *** JOB 171323 ON rails06 CANCELLED AT 2026-09-03T20:44:05 DUE TO TIME LIMIT ***
```

The `.stage.log` has the same three lines and nothing else.

### How many queries it processed: unknowable from the log, by design

**The rerank stage emits no progress output at all.** `execute()` in
`/Users/hamzaiqbal/grad/geodive_lean/geodive/rerank_runner.py` (lines 148-168)
runs `_cache_inputs` → `_visited_result` (fixed) → `_visited_result` (adaptive)
→ `_universe_result` → `_write_outputs` → `atomic_write`, and **prints nothing
until the atomic writes at the very end**. There is no `tqdm`, no per-batch
logging, no periodic flush anywhere in `geodive/maxsim.py` or `geodive/rerank.py`.

Two independent confirmations that silence is normal here, not a symptom:

1. The **previous, successful** run of this same stage produced exactly the same
   silence. `/projects/bdbk/hiqbal/geodive_lean_src/slurm_logs/descent_image.170354.out`
   ends at `=== rerank paper.canonical Wed Sep  2 17:04:44 CDT 2026` with no
   further line, yet that job wrote complete outputs and exited COMPLETED.
2. Python's stdout is block-buffered into the sbatch's `tee` pipe (`run_stage`
   pipes the command; the launcher sets neither `-u` nor `PYTHONUNBUFFERED`), so
   even if a progress line existed it would sit in a 4-8 KB buffer and be lost
   when Slurm SIGKILLs the process.

### Steady progress, not a hang — from sacct

```
JobID   JobName          State    Start                End                  Elapsed   TotalCPU   MaxRSS
171323  geodive_rerank4  TIMEOUT  2026-09-03T12:44:03  2026-09-03T20:44:04  08:00:01  22:16:04
171323.batch  batch      CANCELLED                                          08:00:03  22:16:04   22238548K
```

- **TotalCPU 22 h 16 m over 8 h 00 m elapsed = 2.78 cores busy continuously**
  for the whole eight hours. A hung or deadlocked process would show TotalCPU
  collapsing toward the ~0 of the `.extern` step. It was doing work the entire time.
- **MaxRSS 22.2 GB** is consistent with the loaded inputs: the CSR visit store from
  `descent/budget_sweep.records.npz` (3.8 GB compressed npz, decompressed to
  int32 nodes + int64 offsets in RAM by `CSRVisits` — `geodive/records.py:81-110`,
  loaded eagerly via `np.asarray(archive[...])`, so `row()` is a cheap slice with
  no per-row decompression), plus the 5000x20608 float32 cosine matrix.
- Steps `171323.0`-`.5` at 13:34, 14:00, 14:26, 14:57, 15:12, 15:43 are a
  watcher `srun`-ing onto rails06, not the workload.

**Conclusion for (1):** it stopped inside stage 1 of 5 (`rerank canonical`), at an
unmeasurable point, having produced no output artifact
(`/projects/bdbk/hiqbal/geodive_results/rerank/` contains only the older
`paper.*` files from Sep 3 01:06; no `paper_v4.*` exists). It was under steady
CPU+GPU load throughout — **slow steady progress, not a slowdown and not a hang.**

---

## 2. Expected cost — the published/prior number

### The paper artifacts carry no rerank wall-clock

Grepped `/Users/hamzaiqbal/grad/geodive_lean/paper/artifacts/` for
second/latency/elapsed/duration fields. The only timing fields are
`encoder_seconds` (in `inputs/s_t5_main_full.json` and `inputs/m_f3_pareto.json`,
the encode-cost curve) and two `seconds_per_query` values in
`inputs/s_t8_policies.json`. **No rerank timing was published.**

### The old tree shows the submitted rerank was a much smaller job

`/Users/hamzaiqbal/grad/boundeo_dan/results_pull/unified_2026-08-28/rerank_canonical.json`
is `arm: sizeaware` (one arm), budgets 5/10/15/25 (four), no `universes` block.
File mtimes in that directory show the whole submitted rerank family ran in
pieces of roughly five minutes each (`rerank_maxsim.json` 17:54,
`rerank_plain.json` 17:59, `rerank_canonical.json` 18:00,
`rerank_lowhigh_maxsim_cells.json` 18:25, `rerank_all_arms/` 19:11).
**The submitted artifact is not the same job as `rerank_canonical.yaml`** — the
canonical rebuild is 4 arms x 13 budgets + adaptive + the exhaustive universes.

### The real reference point: a prior *identical* run, and it took 8 h 02 m

`/projects/bdbk/hiqbal/geodive_results/rerank/paper.json` (mtime Sep 3 01:06) is
the same canonical rerank, already completed once:

```
config.arms                 = [sizeaware, cosine, direct_pinball, oracle]
config.candidate_universes  = [visited, cosine_top_200, full_gallery]
config.shortlist            = 200,  allow_tf32 = false
metrics.fixed               = 4 arms x 13 budgets, every cell n = 15000
metrics.adaptive            = 2 arms, n = 15000 each
artifacts.patch_count       = 196
```

It was produced by job **170354 `geodive_descent`**:

```
170354  geodive_descent  COMPLETED  2026-09-02T15:34:03  2026-09-03T01:06:40  09:32:37  Timelimit 12:00:00
```

and its stage banner is `=== rerank paper.canonical Wed Sep  2 17:04:44 CDT 2026`,
the last stage in the job.

> **Prior canonical rerank wall clock: 2026-09-02 17:04:44 -> 2026-09-03 01:06:40
> = 8 h 01 m 56 s**, on one H100, inside a **12-hour** allocation.

The inputs are provably identical: `/projects/bdbk/hiqbal/geodive_data/records/*`
are symlinks to the same `geodive_results/descent/budget_sweep.records.npz` and
`adaptive_maxsim.records.npz` the new config names, and the patch caches are the
same bytes (`patches.gallery.npy` 8,272,216,192 B and `patches.query.npy`
2,007,040,128 B, both dated Aug 17 19:41, reached in the new deploy through the
`caches/image.patches.*` symlinks).

### Comparison

| | prior run (170354) | this run (171323) |
|---|---|---|
| work | 4 arms x 13 budgets + adaptive + 3 universes | identical |
| scorer | per-row (`_single_visited_result`) | padded batch of 32 |
| stage wall clock | **8 h 01 m 56 s** | killed at 8 h 00 m 00 s, unfinished |
| job allocation | 12 h | **8 h** |

**The new job allotted 4 fewer minutes than the historical cost of stage 1 alone,
and then expected four more stages to run after it.** That is the whole story of
the TIMEOUT.

---

## 3. Is `visited_batch 32` the cause? No.

### The deployed code is the same hot path as HEAD

Deploy is `ac39896` (`DEPLOY_COMMIT`), an ancestor-side commit ~20 behind the Mac
HEAD `21f2820`. `git merge-base --is-ancestor a9d01e9 ac39896` = YES, so the
batching commit ("Score visited-set MaxSim in padded batches") *is* in the deploy.
MD5s of the deployed files match `git show ac39896:<path>` exactly
(`geodive/maxsim.py` = `969da102...`, `geodive/rerank.py` = `3c17683d...`),
so nothing was hand-edited on the cluster. `git diff ac39896 HEAD --
geodive/maxsim.py` is **only the deletion of the now-dead `_single_visited_result`
/ `visited_set_maxsim_rank`**; every batched function
(`_padded_visits`, `_shortlist_matrix`, `_batched_visited_result`,
`_candidate_result`) is byte-identical to HEAD. Analysis of the Mac source
therefore describes exactly what ran.

(Config note: `ac39896`'s `rerank_canonical.yaml` lists universes
`[visited, cosine_top_200, full_gallery]` — the older names, matching the
deployed validator `allowed = {"visited","cosine_top_200","full_gallery"}` in
`geodive/rerank_config.py:55`. `visited` is a no-op label there: `evaluate_maxsim_universes`
in the deployed `geodive/rerank.py` only branches on `full_gallery` and
`cosine_top_200`. So the deploy's universe work equals HEAD's `[cosine_shortlist,
full_gallery]`, and equals the prior run's. The chain is self-consistent —
`slurm_logs/make_b1_config.py` sets `SLICE_UNIVERSE = "visited"`, which is valid
against the *deployed* validator even though HEAD's validator would reject it.)

### Why batch 32 cannot be responsible

Checked each candidate failure mode:

- **Repeated work per batch?** No. `_candidate_result` computes `target_tokens`
  and `target_scores` once per call, not per element.
- **O(n^2) path?** No. `CSRVisits.row()` is an offset slice on an in-memory array
  (`geodive/records.py:106-110`); `_source_groups`/`_covering_source` run once
  during `expand_budget_prefixes`, not inside the scoring loop.
- **Encode recomputed per batch element?** No. Patch tokens are read from cache;
  no encoder runs in this stage.
- **Full-gallery pass inside the per-query loop?** Not in the visited path.
  `full_gallery_maxsim_ranks` is a separate universe, called once.
- **CPU/GPU ping-pong?** Yes — but it is *identical per row* at batch 1 and
  batch 32 (see below), so it is not a batching regression.
- **Padding waste?** Bounded and small. In the fixed path `expand_budget_prefixes`
  emits rows sorted by budget, so all 32 rows in a batch share a cap and
  `_padded_visits`' `max_width` padding is zero. In the adaptive path caps are
  heterogeneous, but `shortlist=200` caps candidate width anyway and adaptive
  caps are mostly >200, so waste is marginal on 30,000 of 810,000 rows.
- **Memory blowup?** Peak batched tensors are `[32,64,196,196]` fp32 = 315 MB
  (pairwise) and `[32,64,196,1024]` fp32 = 1.64 GB (candidates) — trivial on an
  80 GB H100, and it would OOM rather than slow down.

**The invariant that settles it:** each row scores its own `min(200, cap)`
candidates. Batching 32 rows gathers 32 x 200 gallery patch rows instead of
1 x 200, thirty-two times. **Per-row gather volume, per-row FLOPs, and per-row
host->device bytes are exactly the same at batch 1 and batch 32.** Batching only
amortises kernel-launch overhead — and this workload is nowhere near
launch-bound. The commit's premise ("scored one row per kernel call, which
dominated the rerank stage") is the part that is wrong, and that is why the
batched attempt (>8 h) is indistinguishable from the unbatched prior run (8 h 02 m)
rather than being the large win it was meant to be.

### The real cost driver, quantified (this *is* a defect, just not a batching one)

Cache geometry, derived from file sizes and `patch_count = 196`:
gallery = `[20608, 196, 1024]` fp16 (8.27 GB); query = `[5000, 196, 1024]` fp16.

Work in one canonical run:
- fixed rows = 4 arms x 13 budgets x 15,000 = **780,000**
- adaptive rows = 2 arms x 15,000 = **30,000**
- candidates per row = `min(200, cap)` ~ 200 -> **1.62e8 visited pairs**
- `full_gallery` = 5,000 x 20,608 = **1.03e8 pairs**; `cosine_top_200` = 1e6
- total ~ **2.65e8 (query, candidate) MaxSim pairs**

Per pair the einsum `bqd,bmkd->bmqk` is 2 x 196 x 196 x 1024 = **7.87e7 FLOP**,
so the run is **~20.9 PFLOP**. Achieved in 28,916 s that is **0.72 TFLOP/s —
about 1.2 % of the H100's ~67 TFLOPS non-TF32 FP32 peak** (`allow_tf32: false`
is set deliberately).

The matching bandwidth figure explains it. Every pair pulls a `[196,1024]` fp16
gallery patch row through `_gather` -> `_to_tensor`
(`geodive/maxsim.py:86-96`), which does `torch.tensor(np.asarray(values)[indices],
device=cuda, dtype=torch.float32)` — a fancy-index read out of the 8.27 GB
**memmap**, a **host-side fp16->fp32 widening**, and a **pageable** H2D copy:

- 2.65e8 x 196 x 1024 x 2 B = **106 TB gathered from host memory**
- as fp32 that is **213 TB over PCIe**
- over 28,916 s: **3.7 GB/s of gather, 7.3 GB/s of H2D** — textbook pageable-copy
  throughput.

So the stage is **host-bandwidth bound at ~1 % of GPU compute**, and has been all
along. The GPU is close to idle. That is consistent with the 2.78-core TotalCPU
signature: a couple of cores doing nothing but numpy fancy-indexing and dtype
widening.

---

## 4. Recommendation

**(a) resubmit with a longer wall clock, now — and land (b) in parallel, not as a
blocker.**

### (a) Resubmit — the immediate, sufficient action

The timeout has a complete, non-defect explanation: 8 h 00 m allocated for
8 h 02 m of stage-1 work plus four more stages.

Stated expected duration for the 5-stage chain in `rerank_final4.sbatch`:

| stage | expected |
|---|---|
| 1. rerank canonical | **~8 h 05 m** (measured 8 h 01 m 56 s for identical work) |
| 2. reference gate | seconds |
| 3. build b1 slice config | instant |
| 4. b1 slice, `visited_batch 1` (1 arm x 1 budget x `visited` = 15,000 rows, 3e6 pairs at the measured 9,166 pairs/s) | **~6 min** + cache/cosine load |
| 5. cross-shape comparison | seconds |
| **total** | **~8 h 30 m** |

Ask for `--time=14:00:00` (12 h is the historically proven envelope for stage 1;
14 h leaves real margin for the added stages and for node variance). Everything
else in that sbatch is sound — the `run_stage`/`PIPESTATUS` hardening and the
preflight `MISSING_INPUT` check are correct and are what turned the earlier
silent exit-0 failures into honest ones.

One free change to the launcher (no repo edit): export `PYTHONUNBUFFERED=1`, or
use `uv run python -u`. As shipped, an 8-hour run is completely blind and any
traceback in the final minutes would be lost in the stdio buffer on SIGKILL.

### (b) The performance defect — worth fixing, in parallel

Not a prerequisite for (a), but the evidence is unambiguous and the payoff is
large: the stage runs at ~1 % of GPU compute because gallery patch tokens are
re-read from a memmap, widened fp16->fp32 on the CPU, and pushed over PCIe
pageable, once per candidate per row.

Named location — `/Users/hamzaiqbal/grad/geodive_lean/geodive/maxsim.py`:

- **lines 86-96**, `_to_tensor` and `_gather`. `_gather` already has a
  `isinstance(values, torch.Tensor)` branch that does a device-side
  `index_select`; it is simply never fed a device tensor in production.
- **lines 110-146**, `_candidate_result` — the loop that calls
  `_gather(gallery, chunk, device)` 4x per batch, 24,375 batches per run.
- **lines 148-183**, `full_gallery_maxsim_ranks` — same issue in its own loop:
  `_to_tensor(gallery_patches[left:right], selected)` re-streams the entire
  8.27 GB gallery for each of the 1,250 query batches (~10 TB).
- feeder: `/Users/hamzaiqbal/grad/geodive_lean/geodive/rerank_runner.py:24-35`,
  `_cache_inputs` -> `load_patch_cache` (`maxsim.py:42-50`), which returns numpy
  memmaps.

The fix: **hold the gallery patch tensor resident on the GPU in fp16**. It is
8.27 GB against 80 GB of HBM. `_gather` then becomes an HBM-speed
`index_select` (~2 TB/s vs the current ~4 GB/s), and the cast to fp32 happens on
device. Estimated result: 106 TB of gather at HBM speed ~ 53 s, plus 20.9 PFLOP
at a realistic 25 TFLOPS ~ 14 min — i.e. **~8 h -> ~20-30 min, a 16-30x saving,
~8 GPU-hours per attempt.**

It is numerically safe: `_maxsim_kernel` already calls `.float()` on both
operands, so the einsum still consumes exactly the same fp32 values (fp16->fp32
widening is exact on host or device), `allow_tf32: false` is untouched, and
results should be bit-identical. The sbatch chain already carries its own guard —
stages 3-5 run the `visited_batch 1` slice and the P8c-1 cross-shape comparison
on identical inputs, which would catch any drift.

### Flags for the caller (not descoped — raised for a decision)

1. **The deploy is ~20 commits behind the Mac HEAD.** `ac39896` vs `21f2820`.
   The rerank hot path is byte-identical, but the canonical YAML is not: HEAD
   renamed `cosine_top_200` -> `cosine_shortlist` and dropped the no-op `visited`
   universe, and HEAD's validator would *reject* the deployed YAML and
   `make_b1_config.py`'s `SLICE_UNIVERSE = "visited"`. The rebuild will emit a
   summary whose `metrics.universes` keys are the old names. Decide whether the
   canonical artifact should carry HEAD's naming before burning another ~8 h.
2. **The canonical rebuild is a different, much larger job than the submitted
   `rerank_canonical.json`** (4 arms x 13 budgets + adaptive + exhaustive
   universes, vs 1 arm x 4 budgets). Worth confirming that is intended, since it
   is the difference between ~5 minutes and ~8 hours.
3. **A completed run of exactly this work already exists** at
   `/projects/bdbk/hiqbal/geodive_results/rerank/paper.json` (Sep 3 01:06, with
   `paper.records.npz`, `paper.adaptive.records.npz`, `paper.universes.npz` and a
   passing `paper.gate_references.json`). If the only reason to re-run is to
   exercise the batched shape, that goal is better served by (b) plus a short
   equivalence run than by another 8-hour repeat.

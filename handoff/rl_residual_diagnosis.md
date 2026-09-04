# Verdict

**(c) NOT REPRODUCIBLE ON CPU because the remaining residual is confined to the CUDA numerical path of pointer behaviour-cloning and/or its validation selection, not to a CPU-reproducible semantic difference in the lean port.** The published pointer and scaler load into the lean classes with an identity parameter-name mapping and strict state-dict validation. On fold-0 TEST query indices `[0, 1150)`, lean CPU rollout of those published weights reproduces all **3,450/3,450** published `(reached, rank)` records. Separately, the actual original and lean trainers, given the same reduced real demonstrations, initial weights, order, and CPU runtime, remain bit-identical in all **23/23** policy tensors after every one of **27** epochs and at their common selected epoch **22**. The two saved full-schedule results are identical after removing interpreter path and elapsed time (SHA-256 `cf853b79255633bcb81117a80e2505fc8cc4c0c156e442db9941d49f3f82f11e`). No lean defect is demonstrated. Both implementations leave deterministic-algorithm and CUDA precision policy implicit, so this is an undocumented reproducibility limitation shared by the protocol: independent CUDA executions are not promised to be bit-portable. A “fix” would be a new deterministic-CUDA protocol (explicit algorithms, cuBLAS workspace, TF32 policy, hardware/software capture), followed by retraining; it could change the selected checkpoint and comparison records and would not recover the already published weights by definition.

# Step 1: published-weight rollout

## Coverage and counts

The TEST IDs came directly from `cell_s0_f0.persistence/selection_metadata.json`. The completed shards cover the first 1,150 of 1,906 ordered TEST queries, or query indices `[0, 1150)`. The remaining 756 queries were not run: even projecting the fastest observed completed six-worker shard (82.35119070799556 wall-seconds for 50 queries) gives 124.51500035048929 nominal worker-minutes for the remainder, above the requested 20 CPU-minute ceiling.

| Budget | Rows | Outcome-exact (`reached`, `rank`) | Outcome mismatch | Visit-order-exact | Visit-only mismatch |
|---:|---:|---:|---:|---:|---:|
| 5% | 1,150 | 1,150 | 0 | 1,148 | 2 |
| 10% | 1,150 | 1,150 | 0 | 1,148 | 2 |
| 25% | 1,150 | 1,150 | 0 | 1,134 | 16 |
| **Total** | **3,450** | **3,450** | **0** | **3,430** | **20** |

The policy parameter mapping is the identity mapping: the persisted keys already match `PointerPolicy.state_dict()` and strict loading succeeds. The scaler arrays likewise map directly to `node_mean`, `node_scale`, `state_mean`, `state_scale`, and `clip`; no renaming or conversion was required.

## The 20 visit-order-only differences

They are **not generally permutations of exact equal-logit ties**. At the first divergent frontier, only 1/20 pairs is exactly tied in the CPU logits. The other 19 have a strict CPU ordering, with absolute gaps from `2.384185791015625e-07` through `7.867813110351562e-06`. All 20 retain the exact published outcome. Recomputing every case with the full 1,906-query feature bank versus its original 50-query shard gives zero difference in cosine, `mu`, `sigma`, scaled node/state features, and logits, so sharding is not the source.

The discrete ordering operation is the final `torch.argmax`: original `/Users/hamzaiqbal/grad/boundeo_dan/scripts/rl_pointer/reinforce.py:114-122`, lean `/Users/hamzaiqbal/grad/geodive_lean_rldiag/geodive/comparisons/rl_pointer/evaluate.py:136-145`. It receives scores from the same persisted weights/scaler and the same reconstructed frontier, but the published feature-bank and policy evaluation ran on CUDA whereas this diagnosis evaluates both on CPU. For all 20 localized frontiers, CPU selects the CPU-rollout action rather than the published CUDA action. Nineteen are strict near-ties after the CPU feature-bank plus policy forward; one is an exact CPU tie and CPU `argmax` follows the earliest frontier position. The unavailable published CUDA feature values and logits prevent distinguishing the feature-bank matmul/head inference from an internal policy kernel as the first changed bit, but this test rules out different frontier insertion order, different CPU feature-bank batching, or a different tie-break rule.

# Training hypotheses

| Hypothesis | Predicted signature | Test | Result |
|---|---|---|---|
| Initialization order / RNG consumption | Different initial tensor or RNG state; otherwise first dropout-bearing forward diverges. | Constructed original and lean policies under stream `policy_init`, compared all tensors and post-constructor CPU RNG state; reset stream `bc_shuffle` before each actual trainer; compared every epoch. | Rejected on CPU: 23/23 tensors exact at initialization, maximum difference 0; RNG states exact; all 27 epoch states exact. Original `seed_torch` calls `torch.manual_seed` and redundantly `torch.cuda.manual_seed_all` (`bc.py:409-413`); lean calls `torch.manual_seed` (`train.py:323`). The installed Torch implementation confirms `manual_seed` seeds all devices. |
| Dropout active in train/eval | Training diverges at the first stochastic microbatch but published-weight eval agrees. | Used the real `train()` path with dropout 0.1 for the first step and full schedule; rollout uses `eval()`. | Rejected on CPU: first gradients, first update, every epoch, histories, and selected state are exact. Both models disable dropout during rollout. Pointer has four dropout sites versus two in the control, so CUDA RNG/kernel sensitivity remains pointer-amplified rather than a source-port difference. |
| Logical-batch versus microbatch weighting | First gradient differs by microbatch-size weighting, especially the final logical batch. | Replayed logical batch 256 in microbatches of 32; recorded eight first-step loss sums and pre-clip gradients. Reviewed original `bc.py:502-520` and lean `train.py:329-336`. | Rejected: all eight loss sums and all 19 gradient-bearing tensors are bit-identical; both divide each microbatch sum by the full logical-batch length. |
| Optimizer construction, step order, AdamW hyperparameters | First parameter update or optimizer group differs despite equal gradients. | Compared optimizer groups and 23 tensors after optimizer step 1 and after each epoch. | Rejected: both use AdamW `lr=0.0003`, betas `(0.9, 0.999)`, eps `1e-08`, weight decay `0.0001`, and the same zero-grad/backward/clip/step order; first and all later updates are exact on CPU. |
| Gradient clipping | Equal pre-clip gradients but different returned norm or post-step weights. | Captured pre-clip gradients, `clip_grad_norm_(..., 1.0)`, and post-step states. | Rejected: both first-step norms are `6.086639881134033`; 19/19 gradients and 23/23 post-step tensors are exact. |
| Checkpoint / epoch selection | Same trajectory but a different best epoch from validation aggregation, patience, or equality handling. | Recomputed the published history selection; then used each actual trainer with validation, patience 5, maximum 30 epochs, and `best - 1e-8`. | Rejected on CPU. Published metadata has 21 history epochs and selects epoch 16 at NLL `3.8154672969895422`, exactly reproduced by the selection scan. The reduced controlled schedule runs 27 epochs and both trainers select epoch 22 at NLL `4.157032781177097`, with identical selected tensors. |
| Pointer-logit tie-breaking | Visit differences are exact ties resolved by different frontier order or node-ID rule. | Reconstructed each of 20 first divergent frontiers and evaluated both candidate logits with the published policy. | Rejected as the general cause: only 1/20 is an exact CPU tie; 19/20 are strict near-ties. Both pointer rollouts use first-maximum `argmax`. The static control instead uses a score plus explicit node-ID secondary key in the original (`run_rl_pointer.py:258-272`). |
| Float32 versus float64 | Feature/loss tensor dtypes or scaler calculations differ before the first update. | Compared materialized node, state, and mask tensors and the complete first step; reviewed both scaler implementations. | Rejected: node/state tensors are exact `torch.float32`, masks exact `torch.bool`, and first losses/gradients exact. Both scaler moment accumulators use NumPy float64 and emit float32 parameters. |
| Demonstration construction and ordering | Oracle values, sampled prefixes, or per-epoch permutation diverge before model arithmetic. | On the first 12 real policy-TRAIN queries, compared oracle arrays, 288 demonstrations in order, and the 288-entry first permutation; full schedule uses each trainer's persistent seeded NumPy RNG. | Rejected: oracle values, demonstrations, and shuffle are exact; the 27-epoch histories and states remain exact. |
| `use_tie_targets` derivation | Different target distribution changes loss from the first exact-V* tie onward. | Read persisted tie metadata and exercised both trainers with its selected rule. | Rejected: 4 of 183,072 unique prefix states are tied, prevalence `2.1849327040727145e-05`, below threshold `0.001`; both therefore use `canonical_smaller_node_index`, not uniform targets. |
| CUDA determinism / precision policy | CPU stays exact, while accelerator reductions/GEMMs perturb pointer weights or validation NLL; the iterative pointer amplifies small changes. | Searched both RL implementations for deterministic/TF32/cuDNN settings; recorded both local runtimes' defaults; localized published-GPU versus CPU rollout choices. | Survives and is the boundary of this diagnosis. Neither trainer sets deterministic algorithms, cuBLAS workspace, cuDNN flags, or TF32 flags. Both local Torch 2.5.1 runtimes report the same defaults: deterministic algorithms false, CUDA matmul TF32 false, cuDNN TF32 true, cuDNN deterministic false, cuDNN benchmark false, matmul precision `highest`, and no `CUBLAS_WORKSPACE_CONFIG`. Cluster-time effective flags were not persisted. |

## CUDA-sensitive operations in the actual BC path

This list distinguishes operations that exist from examples named in the brief that do not exist here.

| Operation | CUDA issue | Does the pointwise control avoid it? |
|---|---|---|
| `nn.Linear` forward and backward GEMMs in node/state/frontier/pointer/value branches (`model.py:23-30,46-54`; original `policy.py:85-95,115-130`) | Floating-point reduction order and cuBLAS algorithm/hardware choice are precision-sensitive; TF32 would further change rounding if enabled. | Partly. Control still has three linear layers, but avoids the pointer's state branch, frontier projection, three pointer projections, pointer output fusion, and value branch. |
| Pointer frontier mean, `(node * valid).sum(1) / count` (`model.py:47-48`; original `policy.py:117-120`) | Parallel sum and its backward are reduction-order-sensitive. | **Yes.** This dynamic ragged-frontier reduction is pointer-only. |
| Pointer frontier maximum, `masked_fill(...).max(1)` (`model.py:49`; original `policy.py:120`) | Values are comparison-sensitive near equality; backward routes gradients through the selected maximum. | **Yes.** This ragged max/context branch is pointer-only. |
| LayerNorm and GELU | LayerNorm mean/variance reductions and their backward are precision-sensitive; GELU is device-kernel approximation-sensitive. | No. Both have LayerNorm and GELU, though the pointer applies additional GELUs in extra branches. |
| Dropout forward/backward | Uses the seeded device RNG. It is normally repeatable in a fixed stack/order, but stream use is sensitive to tensor shapes and call order. | Partly. Control has two dropout calls; pointer has four (two node, two state). |
| Additive fusion, `tanh`, and final `pointer_out` | Elementwise rounding plus a final GEMM can reorder nearly equal action logits; then `argmax` makes the difference discrete. | **Yes.** These fusion operations are pointer-only. |
| Padded-frontier `log_softmax`, target masking, per-state loss sum (`train.py:238-244`; original `bc.py:354-363`) | Softmax/log-sum-exp and sum backward use reductions over a variable padded width and are precision-sensitive. | No. The pointwise control is trained through the same ragged masked loss. Its exact records therefore argue against this shared operation as the sole explanation. |
| Gradient-norm reduction and AdamW update (`train.py:323-336`; original `bc.py:488-520`) | Norm accumulation and optimizer arithmetic are precision-sensitive; automatic foreach selection can be backend-dependent. | No. Both arms share them, although the pointer has more tensors and a deeper graph. |
| `scatter`, `index_add`, `index_put`, or segment-reduction atomics | These would be candidates for CUDA nondeterminism if present. | **Absent from both pointer BC implementations.** No such operation appears in this path. `max` backward routes to selected positions but the source contains no many-to-one scatter/index accumulation. |
| cuDNN autotuning | Can select different convolution/RNN kernels when applicable. | **Irrelevant here.** The pointer is Linear/LayerNorm/GELU/Dropout; there is no convolution or cuDNN RNN in this graph. |

The control's exact published records do not prove that every control weight is bit-identical—the gate compared records—but the control avoids the pointer-only ragged mean/max context, extra state/fusion projections, and iterative policy decisions. It is scored once as a static priority. Those structural differences make it much less able to amplify small CUDA rounding changes, while shared data, loss, AdamW, and clipping remain controlled.

# Decisive cross-implementation test

The reduced dataset uses the first 12 persisted policy-TRAIN IDs and the first 12 persisted policy-VAL IDs, on the real fold-0 induced training forest. Each side receives the same published scaler and variance head, 288 TRAIN demonstrations, 288 VAL demonstrations, the same 23-tensor initial state, and the same `bc_shuffle` stream. The test calls the **actual** original and lean `train_bc` functions. Their validation function is wrapped read-only to snapshot the state after every epoch and after best-state reload.

Under the original interpreter, both trainers:

- run 27 epochs before patience-5 early stopping;
- have exactly equal complete histories;
- match all 23/23 tensors with maximum absolute difference 0 after every epoch;
- have no first divergent epoch;
- select epoch 22 with NLL `4.157032781177097`;
- return identical selected states.

The run takes 68.53197912499309 seconds. Repeating the same cross-implementation test through the lean locked environment gives the same results in 50.29959495802177 seconds. Removing only interpreter and elapsed-time fields gives the same SHA-256 for both JSON artifacts: `cf853b79255633bcb81117a80e2505fc8cc4c0c156e442db9941d49f3f82f11e`.

The earlier first-step artifact remains the finer localization: eight microbatch loss sums, all 19 pre-clip gradient tensors, clip norm `6.086639881134033`, and all 23 post-AdamW policy tensors are bit-identical. Thus there is no hidden CPU divergence that happens to cancel by epoch end.

# Exact commands

All commands below were run from `/Users/hamzaiqbal/grad/geodive_lean_rldiag`. They read the original tree and reference artifacts in place and write only under the designated scratchpad.

## Published-weight rollout shards

The initial shard:

```bash
uv run --locked --no-sync python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/rollout_published_parallel.py --query-start 0 --query-limit 50 --processes 2 --progress-every 25 --output /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/rollout_chunk_0000.json
```

The command that produced completed chunks 50 and 100 was interrupted during chunk 150 when worker count was changed:

```bash
for diag_start in $(seq 50 50 1900); do
  diag_limit=50
  if [ "$diag_start" -eq 1900 ]; then diag_limit=6; fi
  diag_tag=$(printf '%04d' "$diag_start")
  uv run --locked --no-sync python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/rollout_published_parallel.py --query-start "$diag_start" --query-limit "$diag_limit" --processes 2 --progress-every 25 --output "/private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/rollout_chunk_${diag_tag}.json"
done
```

The six-worker command produced completed chunks 150 through 1,100 before the stream disconnection:

```bash
for diag_start in $(seq 150 50 1900); do
  diag_limit=50
  if [ "$diag_start" -eq 1900 ]; then diag_limit=6; fi
  diag_tag=$(printf '%04d' "$diag_start")
  uv run --locked --no-sync python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/rollout_published_parallel.py --query-start "$diag_start" --query-limit "$diag_limit" --processes 6 --progress-every 25 --output "/private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/rollout_chunk_${diag_tag}.json"
done
```

Aggregation and the runtime-ceiling calculation:

```bash
uv run --locked --no-sync python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/aggregate_rollout.py --directory /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag --output /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/rollout_aggregate.json
```

First-divergence feature/logit analysis:

```bash
uv run --locked --no-sync python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/analyze_visit_ties.py --aggregate /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/rollout_aggregate.json --output /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/visit_tie_analysis.json
```

The reported near-tie range and sharding check were printed from the saved analysis with:

```bash
python - <<'PY'
import json
from pathlib import Path
p=Path('/private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/visit_tie_analysis.json')
d=json.loads(p.read_text())
nonzero=[]
for r in d['rows']:
    x=abs(r['full_bank_competing_logits']['reference_minus_chunk'])
    if x: nonzero.append(x)
print('differences',d['differences'])
print('exact_ties',d['full_bank_exact_competing_logit_ties'])
print('strict_near_ties',len(nonzero))
print('min_abs_nonzero',min(nonzero))
print('max_abs_nonzero',max(nonzero))
print('all_outcomes_exact',d['all_outcomes_exact'])
print('full_vs_chunk_any_signal_difference',any(any(v != 0 for v in r['full_vs_chunk_signal'].values()) for r in d['rows']))
PY
```

## First optimizer step and first epoch

```bash
/Users/hamzaiqbal/grad/boundeo_dan/.venv/bin/python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/decisive_training_test.py --queries 12 --per-bin 4 --output /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/decisive_training_oldenv.json

uv run --locked --no-sync python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/decisive_training_test.py --queries 12 --per-bin 4 --output /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/decisive_training_leanenv.json
```

## Actual trainers, full reduced schedule

```bash
/Users/hamzaiqbal/grad/boundeo_dan/.venv/bin/python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/decisive_full_schedule.py --queries 12 --per-bin 4 --epochs 30 --patience 5 --output /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/full_schedule_oldenv.json

uv run --locked --no-sync python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/decisive_full_schedule.py --queries 12 --per-bin 4 --epochs 30 --patience 5 --output /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/full_schedule_leanenv.json
```

Cross-environment payload hash (after deleting only non-comparable interpreter/time fields):

```bash
python - <<'PY'
import json, hashlib
from pathlib import Path
p=Path('/private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag')
for name in ['full_schedule_oldenv.json','full_schedule_leanenv.json']:
    d=json.loads((p/name).read_text())
    d.pop('interpreter'); d.pop('elapsed_seconds')
    blob=json.dumps(d,sort_keys=True,separators=(',',':')).encode()
    print(name,hashlib.sha256(blob).hexdigest())
PY
```

## Local runtime flags

```bash
/Users/hamzaiqbal/grad/boundeo_dan/.venv/bin/python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/runtime_flags.py --output /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/runtime_flags_oldenv.json

uv run --locked --no-sync python /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/runtime_flags.py --output /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag/runtime_flags_leanenv.json
```

The absence of relevant source settings was checked with:

```bash
rg -n "deterministic|allow_tf32|matmul.precision|cudnn.benchmark|CUBLAS_WORKSPACE_CONFIG|set_float32" /Users/hamzaiqbal/grad/boundeo_dan/scripts/rl_pointer geodive eval
```

## Worktree and scratch hygiene

```bash
git -C /Users/hamzaiqbal/grad/geodive_lean_rldiag status --porcelain
find /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag -maxdepth 1 -type f -size +100M -print
du -sh /private/tmp/claude-501/-Users-hamzaiqbal-grad-geodive-lean/e8033e39-c46e-4416-9fb0-f5647f276e84/scratchpad/work/rl_diag
```

The first two commands print nothing; the scratch work directory is 300K. No large scratch output needs deletion.

# What remains open

1. The remaining TEST query indices `[1150, 1906)` (756 queries, 2,268 records) were not rolled out under the new CPU ceiling. The reported conclusion is therefore exact for 3,450 records, not a claim of all-5,718 CPU outcome parity.
2. No lean cluster checkpoint, per-epoch history, or per-step hashes were supplied. Therefore the exact first CUDA divergence—training forward, backward, AdamW update, or validation/checkpoint selection—cannot be localized from the Mac.
3. The settling test is the same 12-TRAIN/12-VAL harness on one CUDA worker, with old and lean code run in the same software process conditions and parameter hashes captured after every optimizer step. At the first mismatch, save per-layer forward activations and post-backward gradients. Repeat once with `torch.use_deterministic_algorithms(True)`, an appropriate `CUBLAS_WORKSPACE_CONFIG`, and explicit TF32 flags. If default mode diverges but deterministic mode does not, the kernel path is established; if both stay exact, compare the actual published and lean-cluster checkpoints/histories and their effective runtime/hardware metadata. This is a reduced 288-TRAIN/288-VAL-state test, not the full cell or nine-cell protocol.
4. Because neither implementation currently records effective CUDA determinism/precision flags, hardware, CUDA/cuBLAS versions, or per-epoch parameter hashes, retrospective attribution below the CUDA-path boundary is impossible. Documentation should say that the tracked reference is canonical and that independent retraining is numerically, not bitwise, reproducible unless a new deterministic protocol is adopted.

# Fresh deploy for the canonical rerank resubmit — PREPARED, NOT RUN

Target: `/projects/bdbk/hiqbal/geodive_lean_b8ef9c6` (merged lean `b8ef9c6`).
Do NOT reuse `/projects/bdbk/hiqbal/geodive_lean_final_src` — that is the stale
`ac39896` deploy whose `eval/configs` YAML the current validator would reject.
Launcher: `rerank_final5.sbatch` in this directory. Nothing below has been run.

```bash
# 1. clone the merged tree (never copy a venv)
ssh -o BatchMode=yes tgi 'git clone --branch lean --depth 1 \
    https://github.com/mvrl/geodive.git /projects/bdbk/hiqbal/geodive_lean_b8ef9c6'

# 2. stamp the commit the launcher asserts
ssh -o BatchMode=yes tgi 'cd /projects/bdbk/hiqbal/geodive_lean_b8ef9c6 \
    && git rev-parse --short HEAD > DEPLOY_COMMIT && cat DEPLOY_COMMIT'   # expect b8ef9c6

# 3. build the env per the tree's own README
ssh -o BatchMode=yes tgi 'bash -lc "module load python/3.11.14 cuda/12.8.1; \
    export UV_CACHE_DIR=/projects/bdbk/hiqbal/.uv_cache; \
    cd /projects/bdbk/hiqbal/geodive_lean_b8ef9c6 && \$HOME/.local/bin/uv sync --locked"'

# 4. the three sidecars are NOT in the repo; copy them from the old deploy
ssh -o BatchMode=yes tgi 'mkdir -p /projects/bdbk/hiqbal/geodive_lean_b8ef9c6/slurm_logs && \
    cp /projects/bdbk/hiqbal/geodive_lean_final_src/slurm_logs/{rerank_gate_final.py,make_b1_config.py,p8c1_compare.py} \
       /projects/bdbk/hiqbal/geodive_lean_b8ef9c6/slurm_logs/'

# 5. stage the launcher
scp -o BatchMode=yes rerank_final5.sbatch \
    tgi:/projects/bdbk/hiqbal/geodive_lean_b8ef9c6/slurm_logs/

# 6. ONLY on an explicit go
ssh -o BatchMode=yes tgi 'cd /projects/bdbk/hiqbal/geodive_lean_b8ef9c6 \
    && sbatch slurm_logs/rerank_final5.sbatch'
```

## Two things to confirm before the go

1. Step 4 copies three sidecars written against the `ac39896` API surface into a `b8ef9c6`
   tree. I read `make_b1_config.py` before flagging it, and the risk is smaller than it
   looks: it loads `--src eval/configs/rerank_canonical.yaml` from the DEPLOY tree, so it
   inherits the fresh schema rather than carrying the stale one. It sets only
   `output`, `visited_batch`, `arms`, `budget_pcts`, `candidate_universes` and pops
   `adaptive_records`. It breaks only if the new validator renamed or retyped one of
   those six. `rerank_gate_final.py` and `p8c1_compare.py` read artifacts and take paths,
   so neither touches config schema.
   Still worth a dry-run of the generated `rerank_b1.yaml` through the new validator
   before the go, since stage 4 of 5 would otherwise die after the expensive stage 1.
   The check is cheap and read-only; I can run it as soon as the deploy exists.
   (Sidecars can equally be scp'd from my own copies in this directory, avoiding any
   dependency on the stale deploy still existing.)
2. Stage 1 is the one that consumed all eight hours of 171323. 14:00:00 is the mandated
   wall clock, but nothing yet establishes that stage 1 fits in it. Whatever the agent
   diagnosing 171323 concludes should land before the go.

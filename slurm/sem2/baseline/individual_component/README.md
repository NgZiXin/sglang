# Wan component changes

From the cluster repo root, submit one video per job.

```bash
cd slurm/sem2/baseline/individual_component
sbatch generate_components.sh
# Optional short pipeline check
COMPONENT_STEPS=3 sbatch generate_components.sh
# Select a different prompt and seed
PROMPT_FILE=/path/to/prompts.json PROMPT_INDEX=0 COMPONENT_SEED=123 sbatch generate_components.sh
```

Uses the same common.sh environment, generation settings, horse prompt and JSON seed
as slurm/generate_wan_t2v.sh by default. Requires PyTorch, NumPy and Matplotlib.
Use a single GPU with eager execution and caching disabled. Temporary hooks keep
the previous residual boundaries per CFG branch and the current pass on GPU.
For 30 blocks of 32760 tokens and 1536 channels in bf16, these snapshots alone
peak around 25.6 GiB. Timing includes instrumentation overhead.

Outputs are under `$SCRATCH/sglang/outputs/sem2/baseline/individual_component/$SLURM_JOB_ID`.
The two PNGs show conditional and unconditional measurements separately.
Replot with `python3 plot_components.py /path/to/job_directory`.
Run `python3 test_components.py` for a CPU test without SGLang.

- **blocks.csv** contains one row per branch, step, block and component.
  Steps and blocks are one-based. Step 2 compares step 2 with step 1.
  The update X is the hidden state after the residual addition minus the state
  before it, including gating and rounding. Experiment 1 divides the L1 norm
  of X's change by the preceding update's L1 norm.
- **steps.csv** reports the unweighted mean of defined block ratios
  (valid_blocks gives the count). Experiment 2 uses R = last block output
  minus first block input, before the output head. Each signed_l1 is the dot
  product of sign(delta R) with delta X, summed over blocks for that component.
  contribution_pct divides this by residual_diff_l1 and multiplies by 100.
  Negative values indicate cancellation. Shares can exceed 100%.
  closure_error is the signed sum minus the independently measured residual
  L1 change. The residual total and closure error repeat on each component row.
  Zero denominators give NaN. These are descriptive measurements of a full run,
  not estimates of the prediction error from skipping computation.

The fourth plot compares adjacent steps by cosine similarity. Each tensor is
flattened across tokens and channels. In steps.csv, residual_cosine_similarity
compares the two full backbone residuals and repeats on all three component rows.
mean_cosine_similarity averages the per-block cosine_similarity values from
blocks.csv for each component. If either vector is zero, its cosine is NaN and
excluded from this average. valid_cosine_blocks records the number included.
Older L1-only CSVs still plot without this panel.

For a full run expect 49 comparisons per branch and 294 summary rows.
Only use completed jobs. The launcher saves the video, prompt, seed and step count.

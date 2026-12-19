# Wan F1–F8 proxy experiment

From the cluster repo root, run

```bash
sbatch slurm/sem2/baseline/fn_proxy_measurement/generate_fn.sh
```

This runs the same horse prompt, seed and Wan settings as
`slurm/generate_wan_t2v.sh`. The script uses one GPU and serial CFG at scale 6.
Keep model caching and compilation off. The video follows the full baseline.
The job writes the video, prompt, seed, CSVs and scatter plots to
`$SCRATCH/sglang/outputs/sem2/baseline/fn_proxy_measurement/$SLURM_JOB_ID/`.

## Reading the results

Start with `summary.csv`, filtering on `probe=cond` and `target=cfg_error`.
Higher Spearman means the probe orders steps better by reuse risk.
Pearson measures linear association. For each Fn the 24 smallest scores
simulate an equal number of hits. Compare their mean and worst errors
(`low_mean`, `low_max`) to the overall mean and the best possible mean
at that budget (`oracle_low_mean`). Ties favor earlier steps. Constant series
give undefined correlations. The plot colors points by step to help spot
outliers or trends driven by denoising time.

## Measurements

`steps.csv` contains 49 adjacent step pairs × 8 prefixes. For each branch,
let X, F and Z be the block stack input, output after n blocks and final
block output. Each change is L1(current − previous) / L1(previous).
Each error is L1(approximate − exact) / L1(exact) at the current step.
Values are fractions. Residuals use model precision and reductions use FP32.

- `probe` measures change in F − X, the Cache-DiT residual signal.
- `whole` measures change in Z − X across the full stack.
- `tail` measures change in Z − F, the residual being reused.
- With B0, approximate Z = current F + previous (Z − F).
  `hidden_error` compares this to current Z. `output_error` compares
  predictions after applying the current output norm and projection.
- `cfg_change` measures change in the exact guided prediction.
  `cfg_error` measures guided prediction error when both branches reuse.
  Unpatchifying just reorders the values, leaving L1 unchanged.

These are isolated one-step errors on one trajectory. Consecutive hits
with older references, accumulated drift, final video quality and speed
require separate experiments. The first step only initializes the reference.

Run `python3 test_fn.py` from this directory for a synthetic CPU check
with PyTorch, NumPy and Matplotlib.

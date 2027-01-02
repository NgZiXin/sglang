# Vanilla TeaCache diagnostics

From the SGLang root on Slurm, run

```bash
sbatch slurm/sem2/exploration/teaCache/baseline/diagnose.sh
```

The launcher uses the existing vanilla baseline setup and runs thresholds 0.04 and 0.08 with the same prompt, seed, CFG and 50 steps. It requires one GPU, sequential CFG and one sample. It writes to `$SCRATCH/sglang/outputs/sem2/exploration/teaCache/baseline/diagnostics/<job_id>/threshold_<tau>/`. Measurement overhead affects timing.

Each directory contains the generation outputs plus

- `diagnostics.csv` with one row per denoising step, timestep, branch modes, embedding changes, proxy and token statistics.
- `diagnostics.json` with grid, weights, polynomial and threshold settings.
- `diagnostics.npz` with CSV columns and arrays of shape [step, token] named `cond_rel_l1`, `uncond_rel_l1`, `velocity` and `sensitivity`. Reshape each row to the stored [frame, height, width] grid.
- `comparisons/step_XX.png` showing all latent frames in temporal order for each metric. Each color scale uses its own 99th percentile pooled across the two runs. Only the display saturates.
- `sensitivity_stats.png` showing mean and median across all tokens, plus velocity and timestep changes. Shaded steps used cached residuals.

## Interpretation

For each CFG branch and token, divide the mean absolute change in projected velocity since the preceding step by the previous mean absolute velocity (floor 1e-8). The combined velocity change is the weighted average of the two branch ratios with weights |CFG| and |CFG − 1|. A cached step uses the actual output head prediction with a reused residual. It does not estimate what a fresh transformer pass would have produced.

Measure relative L1 change in both the timestep embedding and its projection. As in the token-wise experiments, apply the configured polynomial to the selected input change in float32 and floor negative results at zero. This diagnostic proxy is separate from the vanilla cache decision, which retains its original precision and boundary rules. Divide the combined token velocity change by the step proxy plus 1e-8 to obtain raw sensitivity. Within a step the denominator is shared, so the spatial pattern is identical up to scale. No warmup averaging, clipping, alpha blending or rolling maximum is applied.

Step 1 has no preceding measurement. A proxy at or below 1e-8 leaves sensitivity undefined. These entries are NaN and appear as gaps.

To regenerate plots with NumPy and Matplotlib, run the following from this directory on a machine with the output files. Pass the parent job folder to share scales across thresholds.

```bash
python plot_diagnostics.py /path/to/job_folder
```

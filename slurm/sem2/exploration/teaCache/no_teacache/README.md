# Wan 2.1 1.3B full-compute control

Run from the SGLang repository root on Slurm.

```bash
sbatch slurm/sem2/exploration/teaCache/no_teacache/diagnose.sh
```

The job uses the vanilla baseline defaults for the prompt, seed, CFG, resolution, frame count, flow shift and 50 denoising steps. The same PROMPT_INDEX, PROMPT, SEED and CFG overrides are available. Use one GPU and sequential two-branch CFG. Every transformer block must run in order for both branches. The recorder rejects TeaCache, Spectrum, skipped blocks and incomplete pairs.

Results go to `$SCRATCH/sglang/outputs/sem2/exploration/teaCache/no_teacache/<job_id>/`.

- `full_generation.mp4` and `perf.json` include the instrumented run. Measurement overhead affects timing.
- `sensitivity_stats.png` shows mean and median clipped sensitivity, mean and median relative velocity change, and timestep embedding changes.
- `sensitivity_stats_velocity_capped.png` shows the same statistics with the velocity mean and median capped at 0.1 for display. Raw velocities and sensitivity calculations stay unchanged.
- `comparisons_by_frame/frame_XX.png` shows all steps for one latent frame, with relative velocity above sensitivity. Run `python plot_diagnostics.py --frames-only /path/to/job_folder` to rebuild only these images.
- `comparisons/step_XX.png` pairs both spatial maps for all 21 latent frames in time order. Velocity uses a fixed 0–0.1 display scale. Sensitivity uses a fixed 0–1 scale. Use the color bars when comparing different runs.
- `diagnostics.csv`, `diagnostics.json` and `diagnostics.npz` contain step statistics, configuration and per-token arrays in the same layout as baseline diagnostics. No threshold applies.

Each branch measures relative L1 change in projected velocity from the preceding step. Combine the branch ratios using normalized weights |CFG| and |CFG − 1|. Divide by the nonnegative Wan polynomial of the relative timestep projection change plus 1e-8. This proxy is used only for analysis. Each token is capped at 1 before computing statistics. The NPZ keeps the original values in `sensitivity_raw`. No recalibration or warmup averaging is applied. Step 1 has no prior step. Sensitivity is undefined where the proxy is at most 1e-8.

To regenerate figures on a machine with NumPy and Matplotlib, run from this directory.

```bash
python plot_diagnostics.py /path/to/job_folder
```

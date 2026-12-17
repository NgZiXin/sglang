# Euler velocity-change visualization

Run from the cluster checkout:

```bash
sbatch slurm/sem2/baseline_euler/visualization/generate_visualization.sh
```

This repeats `baseline_euler/generate_wan_t2v.sh` with the same model, prompt,
seed, resolution, frame count, CFG, flow shift and 40 Euler steps. The original
baseline files are unchanged. `capture_euler.py` wraps their existing Euler step
and installs the wrapper in spawned SGLang workers too.

Requires the normal SGLang generation environment plus `numpy` and `Pillow`.
The plotting script does not require PyTorch, matplotlib or a GPU.

## Outputs

Default: `$SCRATCH/sglang/outputs/sem2/baseline_euler/visualization/<job-id>/`.
Set `EULER_VIZ_OUTPUT_DIR` before submission to choose another unique directory.

- Generated MP4, prompt and seed.
- `velocity_change.npz`: raw float32 relative changes, sigma/timestep arrays,
  and JSON metadata. Shape `[40,1,21,30,52]` for this baseline.
- `plots/frame_00_all_steps.png` through `frame_20_all_steps.png`: all 40
  denoising steps for each latent video frame, with a shared color scale.
- `plots/step_01_all_frames.png` through `step_40_all_frames.png`: all latent
  frames at each individual step.
- `plots/mean_all_steps.png`: Figure 6 style average over every valid transition.
- `plots/step_statistics.csv` and `plots/plot_metadata.json`.

An MP4 alone cannot recover the model's intermediate velocities. An existing
generation without saved velocity measurements must be rerun with this wrapper.
Instrumentation copies one velocity tensor to CPU per step, and retains only
the previous velocity plus scalar maps. It adds overhead, so do not use this run
for baseline timing comparisons. Supports one GPU, one request, batch size one.

## Metric and interpretation

For each DiT token, compute Eq. 7 from HSA:

`sum(abs(v_current - v_previous)) / max(sum(abs(v_current)), 1e-8)`.

The sums cover all latent channels and the token's `[1,2,2]` patch, not separate
pixel ratios averaged afterward. Captured velocities are the **post-CFG**
predictions passed to the Euler scheduler. They describe changes in denoising
direction, not physical video motion or measured numerical error.

There are 40 velocity evaluations and **39 adjacent comparisons**. Step 1 has
no preceding prediction, so it is saved as NaN and displayed gray/N/A. The mean
uses steps 2-40. No initial zero is invented. One shared 99th-percentile scale
over all valid steps and frames is used by default; values above it saturate
only in the images. Raw measurements and CSV statistics remain unclipped.

Latent frame `f` is approximately associated with decoded video frame `4*f`
for Wan's temporal VAE (the first frame is special). These are final video
reference frames, not decoded intermediate denoising states.

## Replot without running generation

```bash
python3 slurm/sem2/baseline_euler/visualization/plot_velocity.py \
  /path/to/velocity_change.npz --vmax 0.05 --frames 0 5 10 15 20
```

To include final generated frames under each heatmap, like Figure 6:

```bash
python3 -m pip install 'imageio[ffmpeg]'
python3 slurm/sem2/baseline_euler/visualization/plot_velocity.py \
  /path/to/velocity_change.npz --video /path/to/generated.mp4 \
  --output-dir /path/to/plots_with_video --frames 0 5 10 15 20
```

The per-frame 40-step grids show only heatmaps. The per-step grids and mean
figure include reference video frames when `--video` is supplied.

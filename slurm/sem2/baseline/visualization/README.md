# Full-velocity visualization for the Wan baseline

This is an instrumented version of `slurm/generate_wan_t2v.sh`. It keeps the
original **UniPC scheduler and 50-step settings**. It does not install Euler.

## Generate and record

From the cluster repository root:

```bash
sbatch slurm/sem2/baseline/visualization/generate_visualization.sh
```

To use 40 steps instead:

```bash
sbatch --export=ALL,VELOCITY_VIZ_STEPS=40 slurm/sem2/baseline/visualization/generate_visualization.sh
```

Outputs go to `$SCRATCH/sglang/outputs/sem2/baseline/visualization/<job-id>/`.
Set `VELOCITY_VIZ_OUTPUT_DIR` to choose another unique output directory.
Generation requires the normal cluster SGLang environment. Plotting requires
only `numpy` and `Pillow`, with no GPU or PyTorch dependency.

The launcher automatically calls `plot_velocity.py` after generation to create
adjacent-step relative-L1 heatmaps. You can rerun plotting with other metrics
and gaps without rerunning generation.

## What is saved

- The generated MP4, prompt, seed and `generation_config.json`.
- `velocities.npz`: **full, signed velocity tensors**, before channel/patch
  reduction. Keys `velocity_0000` through `velocity_0049` correspond to steps
  1 through 50. Each is float32 with layout `[B,C,F,H,W]`, normally
  `[1,16,21,60,104]` for this configuration. Includes `sigmas`, `timesteps`
  and scalar JSON `metadata`.
- `plots_relative-l1_lag1/`: a grid of all steps for each latent frame, a grid
  of all latent frames for each step, a mean heatmap, raw derived metric maps,
  CSV statistics and plot metadata.

The saved velocity is the **post-classifier-free-guidance model output supplied
to the scheduler**, before UniPC converts it or updates its history. Both signed
values and all latent channels are retained. The raw conditional/unconditional
branches and intermediate transformer activations are not included.

The archive is uncompressed to avoid compression overhead during generation.
For the default 50-step configuration it takes approximately **400 MiB**; a
40-step capture takes approximately 320 MiB. Float32 conversion preserves the
values of ordinary float16/bfloat16 model outputs exactly. Tensor arrays are
written one step at a time, avoiding a whole-trajectory RAM allocation. A
hidden `.partial.npz` is renamed to `velocities.npz` only after all scheduler
steps succeed; failed/incomplete runs are not accepted by the plotter.

Capture adds device-to-host copies and disk writes. Use separate uninstrumented
runs for performance measurements. Supports one GPU, one request, batch size 1.
Use a fresh output directory per generation; existing captures are not replaced.

## Plot a two-step L1 difference

```bash
python3 slurm/sem2/baseline/visualization/plot_velocity.py \
  /path/to/velocities.npz --lag 2 --metric l1
```

This computes `sum(abs(v_i - v_(i-2)))` per DiT token. The sum includes all
channels and the token's `[1,2,2]` latent patch. It is a sum, not a mean.

For relative L1 change:

```bash
python3 slurm/sem2/baseline/visualization/plot_velocity.py \
  /path/to/velocities.npz --lag 2 --metric relative-l1
```

This computes `sum(abs(v_i-v_(i-2))) / max(sum(abs(v_i)), 1e-8)` per token.
The denominator uses the current velocity. `--lag` can be any integer from 1
to number-of-steps minus 1. The first `lag` steps are NaN/N/A, since their
reference does not exist; averages exclude those entries. All later steps
use comparisons from the saved full velocities, not differences of norms.

Results default to `plots_<metric>_lag<lag>/`, so different comparisons coexist.
One common 99th-percentile color scale is used across all steps and frames.
Clipping affects display only. Use `--vmax 0.05` for a fixed maximum or
`--percentile 100` to include the full range. With `--metric l1` the display
scale is in raw L1 units, not relative units.

Optional: restrict displayed latent frames, and place the corresponding final
video frames below the heatmaps as in Figure 6:

```bash
python3 -m pip install 'imageio[ffmpeg]'
python3 slurm/sem2/baseline/visualization/plot_velocity.py \
  /path/to/velocities.npz --lag 2 --metric l1 \
  --frames 0 5 10 15 20 --video /path/to/generated.mp4 \
  --output-dir /path/to/lag2_with_video
```

Latent frame `f` is approximately associated with final decoded video frame
`4*f` under Wan's temporal VAE. These are final reference frames, not decoded
intermediate denoising states. Every selected latent frame gets a full-step
grid; the per-step and mean grids get the optional video reference row.

## Read full tensors for custom analysis

```python
import json
import numpy as np

with np.load("velocities.npz", allow_pickle=False) as data:
    metadata = json.loads(data["metadata"].item())
    v_step_5 = data["velocity_0004"]  # 1-based step 5
    v_step_3 = data["velocity_0002"]  # 1-based step 3
    signed_difference = v_step_5 - v_step_3
    # Further spatial, temporal, channel or norm analysis is now possible.
```

The original adjacent-change-only NPZ files cannot be converted into full
velocities. A fresh generation with this capture entry point is required.

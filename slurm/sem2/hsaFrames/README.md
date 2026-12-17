# Frame-level HSA-50

This is a standalone frame allocation variant of `../hsa/hsa50`, for eager,
single-GPU Wan2.1-T2V-1.3B with dense FlashAttention and 40 Euler steps.

## Allocation

The scheduling unit is a **latent frame**. Wan's temporal VAE compression maps
81 decoded video frames to 21 latent frames; it does not expose independent
denoising trajectories for each decoded frame. With `[1, 2, 2]` DiT patches,
each latent frame contains `(latent_height / 2) * (latent_width / 2)` spatial
tokens. All of those tokens are selected or skipped together.

- `off`: full-frame, 40-step Euler reference, using Wan's original sigma grid.
- `dynamic`: use CFG-combined predicted velocities at steps 0, 1, 2, 3. For each
  frame and each consecutive pair, compute
  `sum(abs(v_now - v_previous)) / max(sum(abs(v_now)), 1e-8)` over all channels
  and spatial positions. Average the three changes, then reserve the
  `ceil(0.16 * latent_frames)` highest-scoring frames for every step. Membership
  stays fixed for the rest of that request. This treats the frame as a single
  larger vector, rather than averaging individually normalized token scores.
- `random`: reserve the same number of whole frames once per request, using a
  private CPU generator seeded with the request seed. Diffusion RNG is unchanged.

As in hsa50, steps 0-3 and 36-39 always evaluate the full sequence; the middle
window also evaluates it at steps divisible by 4. There are 16 full steps and
24 partial steps. Selected frames therefore receive all 40 evaluations; other
frames receive 16 including boundary steps. Original temporal/spatial RoPE
positions are retained. Active queries attend to full cached K/V. K/V and
projected velocities are cached separately for each CFG branch, and **all**
latent frames advance at every Euler step using fresh or cached velocities.

At 81 output frames / 480 x 832, there are 21 latent frames, 1,560 tokens per
frame and 32,760 tokens total. Four whole frames (6,240 tokens) stay active on
partial steps. The token evaluation fraction is
`(16 + 24 * 4/21) / 40 = 0.514286`. Whole-frame rounding means this is an
approximate HSA-50 budget, not a promise of 50% wall time. Short clips can have
much less saving; with one latent frame the fraction is 1.0.

This changes the paper's allocation granularity. It may lose the ability to
focus compute on a small moving subject within a frame. Assess temporal
consistency and quality against both the Euler reference and token-level hsa50.
No first-frame reservation is applied.

## Run

From the repository root on the cluster:

```bash
sbatch slurm/sem2/hsaFrames/run_hsa.sh
# Optional prompt override:
PROMPT="a dog running happily" sbatch slurm/sem2/hsaFrames/run_hsa.sh
```

The runner uses the same model, prompt/seed, generation parameters and timing
summary as hsa50. It generates `off`, `dynamic`, and `random` videos, performance
JSON and logs under `$SCRATCH/sglang/outputs/sem2/hsaFrames/run_<job>_<suffix>/`.
Logs include selected zero-based latent-frame IDs, per-step active frame/token
counts, the realized compute fraction and the finite-value check.

You can also run `hsa.py generate --hsa-mode dynamic` with the same SGLang flags
as hsa50. Use a separate process per mode/preset. Model restrictions and disabled
cache/compile/offload options are identical to hsa50.

## Verify

```bash
python slurm/sem2/hsaFrames/test_hsa.py
# On a configured CUDA cluster with the checkpoint available:
HSA_RUN_GPU_TESTS=1 python slurm/sem2/hsaFrames/test_hsa.py
```

CPU tests cover frame scoring/rounding, complete spatial membership, positional
selection, active-query/full-KV attention, branch isolation, cached velocities,
full refresh, Euler parity, RNG isolation, and hook/scheduler cleanup across
warmup, failure and successive requests. The opt-in GPU test compares full-active
hooks with the real Wan forward on every CFG call of a 40-step small-clip run.
The three-mode SLURM run is the end-to-end speed and video-quality experiment.

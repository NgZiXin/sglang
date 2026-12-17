# Frame-level HSA-25 with rebalancing

This implements the full-step rebalancing policy of `../../hsa/hsa25_rebalance`
for whole latent frames, with an additional SemCache-inspired `motion` mode.
It is independent of the fixed-membership HSA-25 and HSA-50 entry points.

## Schedule and allocation

All modes use 20 Euler steps on Wan's original sigma/timestep grid. Every frame
is evaluated at steps **0, 1, 4, 8, 12, 16, 18, 19** (zero-based). The other
12 steps evaluate only `ceil(0.16 * latent_frame_count)` selected frames.
Every spatial token in a frame is selected or skipped together.

Rebalancing runs **after a full model evaluation**, using the CFG-combined
velocity and the latent/sigma before the Euler update. The new selection is
used on subsequent partial steps. Membership stays fixed between full steps;
partial-step predictions never drive selection. Full refreshes update the dense
K/V and velocity caches before any newly selected frame is used.

- `dynamic` (default): compare each frame's latest full-compute velocity with
  its previous full-compute velocity. Rank by
  `sum(abs(v_now - v_previous_full)) / max(sum(abs(v_now)), 1e-8)`, summing over
  channels and spatial positions. Step 0 initializes the previous prediction;
  step 1 provides the first ranking, ready for partial step 2. There is no
  four-step bootstrap, warmup average, or score contribution from partial steps.
- `motion`: at every full step, estimate the clean latent as
  `z0_hat = sample - sigma * cfg_combined_velocity`. Apply the same TMM formula
  as frame-level HSA-50: compare adjacent frames using
  `norm(z0_hat[f] - z0_hat[f-1], 2) /
  (norm(z0_hat[f], 2) + norm(z0_hat[f-1], 2) + 1e-8)`.
  The first frame inherits the first pair's score. A single frame scores zero.
  This measures changes across video frames, while `dynamic` measures changes
  across full denoising evaluations. Early clean predictions may be inaccurate;
  this is an experimental allocation heuristic, not the full SemCache method.
- `random`: draw a new uniformly random frame subset after each full step,
  using a private CPU generator seeded by the request. Like the token reference,
  an initial constructor draw precedes the first full-step draw. Diffusion RNG
  is unchanged. The same subset is used for both CFG branches and remains fixed
  on intervening partial steps.
- `off`: full-compute 20-step Euler baseline, without allocation or rebalancing.

Dynamic and motion use FP32 scores, exact top-k membership, and stable ties
preferring lower frame IDs. All frames advance at every Euler step. Active
queries attend to the full K/V cache, and skipped frames reuse their latest
projected velocities; caches remain separate for positive and negative CFG.
RoPE uses each token's original temporal and spatial position.

For 81 decoded frames at 480 x 832, the latent contains 21 frames, each with
1,560 spatial tokens. Four frames (6,240 tokens) stay active on partial steps.
The realized token fraction is `(8 + 12 * 4/21) / 20 = 0.514286` of the 20-step
grid, or **0.257143 of the 40-step reference**. Rebalancing changes membership,
not these counts. The compute fraction does not guarantee a wall-time speedup.

## Run

From the repository root on the configured cluster:

```bash
sbatch slurm/sem2/hsaFrames/hsa25_rebalance/run_hsa.sh
PROMPT="a dog running happily" sbatch slurm/sem2/hsaFrames/hsa25_rebalance/run_hsa.sh
```

The runner generates `off`, `dynamic`, `random`, and `motion` videos with the
same prompt/seed. It saves videos, performance JSON and logs under
`$SCRATCH/sglang/outputs/sem2/hsaFrames/hsa25_rebalance/run_<job>_<suffix>/`
and compares each mode's denoising time with the 20-step Euler baseline.

You can also call `hsa.py generate --hsa-mode motion --num-inference-steps 20`
with the same SGLang flags as the sibling frame-level experiments. Requirements:
eager, single-GPU Wan2.1-T2V-1.3B, dense FlashAttention, fixed-resolution batch
size one, no distributed/parallel CFG, compile, CUDA graphs, transformer offload,
or other cache methods. Use a separate process per preset/mode.

Logs report rebalancing steps, selected latent frame IDs after every rebalance,
per-step active counts, finite-value checks and the actual compute fractions.
Motion additionally logs its latest TMM scores. Logged IDs are zero-based.

## Verify

```bash
python slurm/sem2/hsaFrames/hsa25_rebalance/test_hsa.py
# Optional real-model forward parity on the CUDA cluster:
HSA_RUN_GPU_TESTS=1 python slurm/sem2/hsaFrames/hsa25_rebalance/test_hsa.py
```

CPU checks cover full-step-only updates, dynamic initialization, changing motion
rankings, complete-frame selection and budget, seeded random resampling,
full-context attention, CFG cache isolation across changed selections, original
RoPE positions, Euler parity, request cleanup, CLI and spawned workers. GPU
verification checks full-active hooks against the actual Wan forward. End-to-end
quality and performance need the four-mode SLURM run.

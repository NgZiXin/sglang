# Frame-level HSA-25

This matches the token-level `../../hsa/hsa25` preset while allocating entire
latent frames. It reuses `../hsa50/hsa.py` for frame expansion, KV caching,
original-position RoPE, separate CFG caches, cached Euler integration and cleanup.
Keep the sibling `hsa50` directory available.

## Schedule and modes

- 20 Euler steps on Wan's original 20-step sigma/timestep grid.
- `random` (default): select `ceil(0.16 * latent_frames)` frames once using the
  request seed and a private CPU RNG. Every spatial token of a selected frame is
  active on all 20 steps.
- `off`: full-compute 20-step Euler baseline.
- Steps 0, 1, 4, 8, 12, 16, 18 and 19 always evaluate every frame. On the other
  12 steps, only selected frames receive fresh transformer computation. All
  frames advance at every Euler step using fresh or cached velocities.

Like the reference HSA-25, this preset supports `off` and `random` only. It does
not use HSA-50's four-step dynamic or motion bootstrap: its initial full-rate
margin is only two steps. HSA-50 retains all its existing modes and behavior.

For 81 decoded video frames at 480 x 832, Wan uses 21 latent frames with 1,560
tokens each. Four latent frames (6,240 of 32,760 tokens) remain active on partial
steps. This yields `(8 + 12 * 4/21) / 20 = 0.514286` of the 20-step token budget,
or **0.257143 of the full 40-step reference**. Whole-frame rounding makes this
an approximate HSA-25 budget; measured wall time can differ. `off` uses half
the 40-step token budget. A single-latent-frame clip cannot benefit from frame
skipping, even in random mode.

The model restrictions match HSA-50: eager, single-GPU Wan2.1-T2V-1.3B, dense
FlashAttention, fixed resolution, batch size one, no distributed/parallel CFG,
compilation, CUDA graphs, transformer offload or other caching schemes.

## Run

From the repository root on the cluster, submit one mode per job:

```bash
sbatch slurm/sem2/hsaFrames/hsa25/run_hsa.sh        # random
sbatch slurm/sem2/hsaFrames/hsa25/run_hsa.sh off    # 20-step baseline
PROMPT="a dog running happily" sbatch slurm/sem2/hsaFrames/hsa25/run_hsa.sh random
```

The runner preserves the reference preset's model and generation parameters,
prompt manifest and seed, and writes videos, performance JSON and logs under
`$SCRATCH/sglang/outputs/sem2/hsaFrames/hsa25/<mode>_<job>_<suffix>/`.
Each performance file must contain exactly 20 measured denoising steps.

For direct SGLang CLI use:

```bash
python slurm/sem2/hsaFrames/hsa25/hsa.py generate --hsa-mode random \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --prompt "a horse galloping across an open field" --num-inference-steps 20 \
  --num-gpus 1 --attention-backend fa --enable-torch-compile false \
  --enable-breakable-cuda-graph false --dit-cpu-offload false \
  --dit-layerwise-offload false
```

Use a separate process for each preset and mode. Logs report selected latent
frame IDs, active frame/token counts and both the 20-step and 40-step compute
fractions.

## Verify

```bash
python slurm/sem2/hsaFrames/hsa25/test_hsa.py
# Optional real-model full-active forward parity, on the CUDA cluster:
HSA_RUN_GPU_TESTS=1 python slurm/sem2/hsaFrames/hsa25/test_hsa.py
```

The shared numerical, cache, attention, RoPE, CFG and request-lifecycle checks
run on the 20-step schedule. Additional checks cover whole-frame budget rounding,
RNG isolation, CLI defaults and mode rejection, and spawned-worker installation
of the 20-step preset. GPU video quality and speed require the SLURM experiment.

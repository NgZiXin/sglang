# Frame-level HSA-25 with layerwise selection

This adapts `../../hsa/25layerwise_select` to select **whole latent frames** at
every transformer block on every partial denoising step. It supports `dynamic`
(default), `motion`, `random`, and `off` and uses the reference's one-sixth budget.

## Run

Submit one mode per job from the repository root on the configured cluster:

```bash
sbatch slurm/sem2/hsaFrames/25layerwise_select/run_hsa.sh dynamic
sbatch slurm/sem2/hsaFrames/25layerwise_select/run_hsa.sh motion
sbatch slurm/sem2/hsaFrames/25layerwise_select/run_hsa.sh random
sbatch slurm/sem2/hsaFrames/25layerwise_select/run_hsa.sh off
```

Default: `dynamic`. Override the prompt with `PROMPT="..." sbatch ...`.
Direct CLI: `python slurm/sem2/hsaFrames/25layerwise_select/hsa.py generate
--hsa-mode motion ...` with the same model/flags as the sibling experiments
and exactly 20 inference steps. Run each preset and mode in a separate process.

The runner saves the prompt/seed, video, performance JSON and log under
`$SCRATCH/sglang/outputs/sem2/hsaFrames/25layerwise_select/recompute_per_4/<mode>_<job>_<suffix>/`.
It verifies that the performance JSON contains exactly 20 measured steps.

## Schedule and budget

Steps **0, 1, 4, 8, 12, 16, 18, 19** (zero-based) evaluate every frame. On each
of the other 12 steps, every transformer block independently selects exactly
`ceil(latent_frame_count / 6)` frames. Every spatial token within a selected
frame is active. Both CFG branches reuse that layer's subset for that step.

For 81 decoded frames at 480 x 832, Wan has 21 latent frames with 1,560 spatial
tokens each. Each partial block processes four complete frames / 6,240 tokens,
while its self-attention reads the full 32,760-token K/V cache. The block token
fraction is `(8 + 12 * 4/21) / 20 = 0.514286` of Euler-20, or **0.257143 of
Euler-40**. With a frame count divisible by six, it is exactly 0.25 of Euler-40.
A one-latent-frame clip cannot skip any frames. This is the reference's **1/6**
budget, rather than the fixed presets' 0.16 fraction, and rounding is by frames.

These fractions describe active transformer tokens. They do not include dense
output normalization, scoring, cache traffic or gathering/scattering overhead,
and do not establish a wall-time speedup.

## Selection modes

- `dynamic`: for each frame, compare this layer's current dense input with that
  branch's input to the same layer on the preceding denoising step. Score
  `sum(abs(current - previous)) / max(sum(abs(current)), 1e-8)`, summing over
  spatial tokens and hidden channels within a frame. Keep the highest scores.
  Input history is branch-local and updated on every full and partial step.
  The first CFG branch visiting a layer chooses membership; the other reuses it.
- `motion`: reshape the current dense layer input into frame feature vectors,
  flattening spatial tokens and hidden channels. Apply the SemCache-inspired
  adjacent-frame score `norm(h[f] - h[f-1], 2) /
  (norm(h[f], 2) + norm(h[f-1], 2) + 1e-8)`. The first frame inherits the first
  pair's score; a single frame scores zero. Selection is recomputed separately
  at each layer and partial step and shared across CFG in the same way as dynamic.
- `random`: use a private seeded CPU RNG to sample whole frames without
  replacement independently for each layer and partial step. The second CFG
  branch reuses the same subset. The diffusion RNG is unchanged.
- `off`: full-compute 20-step Euler baseline, without hooks or frame selection.

Scoring uses FP32. Dynamic/motion ties prefer lower frame indices; selections
always contain the exact frame count, with tokens restored to original order.

The layerwise `motion` score uses **current hidden features**, not the predicted
clean latent used by `hsa50` and `hsa25_rebalance`: final velocity predictions are
unavailable before a layer makes its selection. This is a feature-space motion
proxy, not optical flow or a full SemCache implementation. Appearance changes
also affect it. Later layers can receive a mixture of fresh and cached upstream
features; those approximate inputs participate in both dynamic and motion scores.

This differs from `hsa25_rebalance`, which selects after full steps and keeps
membership fixed across all layers and intervening partial steps.

## Caches and constraints

Each block gathers its selected frames' tokens and matching original RoPE rows.
Fresh K/V entries overwrite selected positions in the full branch-local cache;
active queries attend to both fresh and cached K/V. Fresh block outputs scatter
into a dense hidden-state cache, retaining skipped outputs. The next block
receives that dense grid and chooses its own frames. The final block's subset
also drives the output projection, with skipped projected velocities cached.
All latent frames advance at every Euler step using the latest cached velocity.

The dense hidden-state caches, and dynamic mode's input histories, increase GPU
memory use. K/V, hidden states, input histories and projected velocities remain
separate for each CFG branch. Hooks and caches are cleaned up on success or error.

Restrictions match the reference: eager, single-GPU Wan2.1-T2V-1.3B, dense
FlashAttention, fixed resolution, batch size one; no distributed/parallel CFG,
compilation, CUDA graphs, transformer offload or other caching methods.

## Verify

```bash
python slurm/sem2/hsaFrames/25layerwise_select/test_hsa.py
```

CPU tests cover whole-frame budgets, per-layer/per-partial-step selection,
dynamic history, feature-space motion scores, CFG subset sharing and cache
isolation, full-step parity, full-context K/V attention, original RoPE positions,
skipped-cache preservation, projection restoration, Euler integration, worker
startup, CLI selection and request cleanup/repeatability after partial-step
failures. GPU compatibility, video quality and actual speed still require cluster
runs. Logs report active frames and tokens **per layer per step**.

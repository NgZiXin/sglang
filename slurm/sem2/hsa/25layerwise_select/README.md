# HSA-25 layerwise selection

Run one mode on the cluster:

```bash
sbatch slurm/sem2/hsa/25layerwise_select/run_hsa.sh dynamic
sbatch slurm/sem2/hsa/25layerwise_select/run_hsa.sh random
sbatch slurm/sem2/hsa/25layerwise_select/run_hsa.sh off
```

Default: `dynamic`. Direct CLI: `python slurm/sem2/hsa/25layerwise_select/hsa.py generate --hsa-mode dynamic ...` with the same Wan arguments as `25random` and exactly 20 inference steps.

This keeps `25random`'s Euler sigma grid, prompt, seed, and full-compute schedule. Zero-based steps 0, 1, 4, 8, 12, 16, 18, 19 compute all tokens. At every block on each other step, it selects exactly `ceil(token_count / 6)` tokens. The percentage is fixed; membership changes. This gives approximately 25% of the block token computation of Euler-40, subject to rounding.

- `random`: sample without replacement independently for each layer and partial step, using a separate seeded CPU generator. Both CFG branches reuse the layer's subset.
- `dynamic`: at each layer, rank tokens by `sum(abs(current_input - previous_step_input)) / max(sum(abs(current_input)), 1e-8)` across hidden channels. Keep the highest scoring one-sixth. The first CFG branch to visit that layer chooses; the other branch reuses its indices. Input history is branch-local and updated on every step, including partial steps.
- `off`: dense Euler-20, without token hooks.

Dynamic uses layer hidden-state changes because fresh full-grid output velocities are unavailable before a partial layer runs. Later layers see a mixture of fresh and cached upstream outputs. These approximate states drive selection too. This differs from `hsa25_rebalance`, which ranks full-compute CFG-combined velocity changes only after full steps.

Each block gathers its selected inputs and matching RoPE rows, updates only their K/V cache entries, and attends over the full cached K/V grid. It scatters fresh block outputs into a dense branch-local output cache; skipped outputs retain their most recent computed values. The next block receives that dense grid and chooses its own subset. The final block's selection drives the output projection, whose skipped velocity entries remain cached. Output normalization remains dense.

Dense per-layer hidden caches, and input histories for dynamic mode, increase GPU memory use. Scoring, gathering, scattering, and cache traffic add runtime beyond the token-compute fraction. Measure actual timing and output quality on the GPU; CPU checks do not establish a speedup or real Wan compatibility.

The same eager, single-GPU Wan2.1-T2V-1.3B restrictions as the sibling experiments apply. Spawned GPU workers install this preset too. Run CPU checks with PyTorch installed:

```bash
python slurm/sem2/hsa/25layerwise_select/test_hsa.py
```

Checks cover per-layer/per-step selection, CFG membership sharing and cache separation, full-step equivalence, dense K/V attention, inactive cache preservation, RoPE selection, output restoration, hook cleanup, and the Euler update. Logs report active tokens **per layer per step**; token fraction excludes selection/cache overhead.

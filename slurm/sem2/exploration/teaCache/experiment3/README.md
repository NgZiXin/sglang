# Token-Wise TeaCache Experiment 3 (Periodic Full Refresh, K=8, thresh=0.04)

Based on `experiment2`, adding a **periodic full KV/residual refresh** every `K` steps during the selective phase (without updating sensitivity `s`).

With the default `WARMUP_STEPS=10` and `FULL_REFRESH_INTERVAL=8` over 50 denoising steps, full refreshes execute at steps `18, 26, 34, 42, 50` (every step where `(step - warmup_steps) % K == 0`). At each refresh step:
- All `N` tokens run a dense forward pass on both CFG branches (`cond` and `uncond`).
- Per-block `(K, V)` caches and cached residuals are completely overwritten.
- The per-token error accumulator `E` is reset to `0`.
- Warmup sensitivity `s` is **not** modified.

## Submit

From the SGLang repo root on the cluster:

```bash
sbatch slurm/sem2/exploration/teaCache/experiment3/generate.sh
```

Defaults:
- Prompt: `"a horse galloping across an open field"`
- Seed: `42`
- Geometry: `480x832`, `81` frames, `16` fps (`21 x 30 x 52 = 32,760` latent patch tokens)
- Sampling: `50` steps, `guidance_scale=6`, `flow_shift=8`, separate CFG calls, 1x H100
- TeaCache: `use_ret_steps=true`, `thresh=0.04`, `start_skipping=5`, `warmup_steps=10`, `sens_start_step=5`, `s_min=0.001`, `s_max=1.0`, `full_refresh_interval=8`

## Override Hyperparameters

```bash
# Sweep refresh interval (0 disables periodic refresh):
FULL_REFRESH_INTERVAL=10 sbatch slurm/sem2/exploration/teaCache/experiment3/generate.sh
FULL_REFRESH_INTERVAL=0 sbatch slurm/sem2/exploration/teaCache/experiment3/generate.sh

# Sweep threshold:
TEA_THRESH=0.08 FULL_REFRESH_INTERVAL=8 sbatch slurm/sem2/exploration/teaCache/experiment3/generate.sh
```

Supported overrides: `PROMPT`, `SEED`, `CFG`, `WARMUP_STEPS`, `SENS_START_STEP`, `TEA_THRESH`, `S_MIN`, `S_MAX`, `USE_RET_STEPS`, `START_SKIPPING`, `FULL_FALLBACK_FRAC`, `FULL_REFRESH_INTERVAL`.

## Saved Outputs

Written to `$SCRATCH/sglang/outputs/sem2/exploration/teaCache/experiment3/<job-id>/`:

| File | Contents |
| :--- | :--- |
| `token_teacache.mp4` | Generated video |
| `config.json` | Run configuration (including `full_refresh_interval`) and TeaCache polynomial coefficients |
| `sensitivity.npz` | `s_raw` (unclamped mean), `s_clamped`, `s_samples`, `s_sample_steps`, `num_warmup_pairs` |
| `steps.csv` | Per-step telemetry including `mode` (`full`/`skip`/`partial`) and `periodic_refresh` (`0`/`1`) |
| `per_step_arrays.npz` | Compressed `steps`, `active_masks` (`uint8 [T_sel, N]`), `E_snapshots` (`float16 [T_sel, N]`) for all selective steps |
| `prompt.txt`, `seed.txt` | Reproducibility metadata |

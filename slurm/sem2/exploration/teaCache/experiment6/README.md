# Token-Wise TeaCache Experiment 6 (Periodic Full Refresh K=8, Shared Mask with Mean Cond/Uncond Sensitivity)

Copy of `experiment3` that keeps a **shared active mask and accumulator `E`** across `cond` and `uncond` CFG branches, while combining both branches' warmup sensitivities via elementwise **`mean(s_cond, s_uncond)`** (configurable via `SENS_COMBINE=mean|max|cond`).

All other defaults match `experiment3`:
- Prompt: `"a horse galloping across an open field"`
- Seed: `42`
- Geometry: `480x832`, `81` frames, `16` fps (`21 x 30 x 52 = 32,760` latent patch tokens)
- Sampling: `50` steps, `guidance_scale=6`, `flow_shift=8`, separate CFG calls, 1x H100
- TeaCache: `use_ret_steps=true`, `thresh=0.04`, `start_skipping=5`, `warmup_steps=10`, `sens_start_step=5`, `s_min=0.001`, `s_max=1.0`, `full_refresh_interval=8`, `sens_combine=mean` (refreshes at steps `18, 26, 34, 42, 50`)

## Submit

From the SGLang repo root on the cluster:

```bash
sbatch slurm/sem2/exploration/teaCache/experiment6/generate.sh
```

## Override Hyperparameters

```bash
# Match experiment3 1507443 / experiment5 1508510 threshold (0.08):
TEA_THRESH=0.08 sbatch slurm/sem2/exploration/teaCache/experiment6/generate.sh

# Try elementwise max(s_cond, s_uncond) instead of mean:
SENS_COMBINE=max TEA_THRESH=0.08 sbatch slurm/sem2/exploration/teaCache/experiment6/generate.sh
```

Supported overrides: `PROMPT`, `SEED`, `CFG`, `WARMUP_STEPS`, `SENS_START_STEP`, `TEA_THRESH`, `S_MIN`, `S_MAX`, `USE_RET_STEPS`, `START_SKIPPING`, `FULL_FALLBACK_FRAC`, `FULL_REFRESH_INTERVAL`, `SENS_COMBINE`.

## Saved Outputs

Written to `$SCRATCH/sglang/outputs/sem2/exploration/teaCache/experiment6/<job-id>/`:

| File | Contents |
| :--- | :--- |
| `token_teacache.mp4` | Generated video |
| `config.json` | Run configuration (`sens_combine`, `full_refresh_interval`, `periodic_refresh_steps`) and TeaCache polynomial coefficients |
| `sensitivity.npz` | `s_raw` (combined), `s_clamped`, `cond_s_raw`, `uncond_s_raw`, `cond_s_samples`, `uncond_s_samples`, `s_sample_steps`, `s_sample_prev_steps`, `s_sample_deltas`, `num_warmup_pairs` |
| `steps.csv` | Per-step telemetry matching `experiment3` (`mode`, `periodic_refresh`, `active_count`, `active_frac`, `E_*`, `cond_ms`/`uncond_ms`/`total_ms`, `cond_vel_rel_change`) |
| `per_step_arrays.npz` | Compressed `steps`, `active_masks` (`uint8 [T_sel, N]`), `E_snapshots` (`float16 [T_sel, N]`) for all selective steps |
| `prompt.txt`, `seed.txt` | Reproducibility metadata |

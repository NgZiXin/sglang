# Token-Wise TeaCache Experiment 7 (Periodic Full Refresh K=8 + Online Sensitivity Recalibration)

Builds on `experiment6` (shared active mask and accumulator `E` across `cond` and `uncond` CFG branches, combined via `SENS_COMBINE=cfg|mean|max|cond`, default `cfg`) and adds **online sensitivity recalibration at every full recomputation step** in the selective phase using the transition from the previous full recomputation step `p -> t`:

- Tracks `prev_full_v` (projected output per branch at the last full step) and `delta_since_prev_full` (accumulated `delta_t` across all skipped and partial steps since `prev_full_step`).
- At every selective-phase full recompute step (periodic refresh at steps `18, 26, 34, 42, 50`, or fallback/100% active), computes `s_hat` from `p -> t`, blends with `s_raw` via `RECALIB_ALPHA` (default `1.0` = direct replacement), clamps to `[s_min, s_max]`, and updates `s`.

Defaults match `experiment6`:
- Prompt: `"a horse galloping across an open field"`
- Seed: `42`
- Geometry: `480x832`, `81` frames, `16` fps (`21 x 30 x 52 = 32,760` latent patch tokens)
- Sampling: `50` steps, `guidance_scale=6`, `flow_shift=8`, separate CFG calls, 1x H100
- TeaCache: `use_ret_steps=true`, `thresh=0.08`, `start_skipping=5`, `warmup_steps=10`, `sens_start_step=5`, `s_min=0.001`, `s_max=1.0`, `full_refresh_interval=8`, `sens_combine=cfg`, `recalib_alpha=1.0`

## Submit

From the SGLang repo root on the cluster:

```bash
sbatch slurm/sem2/exploration/teaCache/experiment7/generate.sh
```

## Override Hyperparameters

```bash
# Try EMA blending (50% new, 50% old) instead of full replacement:
RECALIB_ALPHA=0.5 sbatch slurm/sem2/exploration/teaCache/experiment7/generate.sh
```

Supported overrides: `PROMPT`, `SEED`, `CFG`, `WARMUP_STEPS`, `SENS_START_STEP`, `TEA_THRESH`, `S_MIN`, `S_MAX`, `USE_RET_STEPS`, `START_SKIPPING`, `FULL_FALLBACK_FRAC`, `FULL_REFRESH_INTERVAL`, `SENS_COMBINE`, `RECALIB_ALPHA`.

## Saved Outputs

Written to `$SCRATCH/sglang/outputs/sem2/exploration/teaCache/experiment7/<job-id>/`:

| File | Contents |
| :--- | :--- |
| `token_teacache.mp4` | Generated video |
| `config.json` | Run configuration (`sens_combine`, `recalib_alpha`, `recalib_steps`, `full_refresh_interval`, `periodic_refresh_steps`) |
| `sensitivity.npz` | Warmup sensitivity arrays plus `recalib_steps`, `recalib_prev_steps`, `recalib_deltas`, `recalib_s_raw`, `recalib_s_clamped` |
| `steps.csv` | Per-step telemetry matching `experiment6` |
| `per_step_arrays.npz` | Compressed `steps`, `active_masks` (`uint8 [T_sel, N]`), `E_snapshots` (`float16 [T_sel, N]`) for all selective steps |
| `prompt.txt`, `seed.txt` | Reproducibility metadata |

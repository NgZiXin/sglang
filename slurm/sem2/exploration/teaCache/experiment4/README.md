# Token-Wise TeaCache Experiment 4 (Periodic Full Refresh K=8, No Max Clamping)

Copy of `experiment3` with **no upper clamp on sensitivity `s`** (`S_MAX=none`), so per-token sensitivity values can exceed `1.0` (only the lower floor `s_min=0.001` is applied).

All other defaults match `experiment3` for a direct comparison:
- Prompt: `"a horse galloping across an open field"`
- Seed: `42`
- Geometry: `480x832`, `81` frames, `16` fps (`21 x 30 x 52 = 32,760` latent patch tokens)
- Sampling: `50` steps, `guidance_scale=6`, `flow_shift=8`, separate CFG calls, 1x H100
- TeaCache: `use_ret_steps=true`, `thresh=0.04`, `start_skipping=5`, `warmup_steps=10`, `sens_start_step=5`, `s_min=0.001`, `s_max=none`, `full_refresh_interval=8` (refreshes at steps `18, 26, 34, 42, 50`)

## Submit

From the SGLang repo root on the cluster:

```bash
sbatch slurm/sem2/exploration/teaCache/experiment4/generate.sh
```

## Override Hyperparameters

```bash
# Re-enable an upper cap (e.g. 1.0 or 2.0):
S_MAX=2.0 sbatch slurm/sem2/exploration/teaCache/experiment4/generate.sh

# Disable periodic refresh while testing unclamped sensitivity:
FULL_REFRESH_INTERVAL=0 sbatch slurm/sem2/exploration/teaCache/experiment4/generate.sh

# Sweep threshold:
TEA_THRESH=0.08 sbatch slurm/sem2/exploration/teaCache/experiment4/generate.sh
```

Supported overrides: `PROMPT`, `SEED`, `CFG`, `WARMUP_STEPS`, `SENS_START_STEP`, `TEA_THRESH`, `S_MIN`, `S_MAX`, `USE_RET_STEPS`, `START_SKIPPING`, `FULL_FALLBACK_FRAC`, `FULL_REFRESH_INTERVAL`.

## Saved Outputs

Written to `$SCRATCH/sglang/outputs/sem2/exploration/teaCache/experiment4/<job-id>/`:

| File | Contents |
| :--- | :--- |
| `token_teacache.mp4` | Generated video |
| `config.json` | Run configuration (`s_max` is `null` when uncapped) and TeaCache polynomial coefficients |
| `sensitivity.npz` | `s_raw`, `s_clamped` (lower-floored only when `s_max=None`), `s_samples`, `s_sample_steps`, `num_warmup_pairs` |
| `steps.csv` | Per-step telemetry including `mode` (`full`/`skip`/`partial`) and `periodic_refresh` (`0`/`1`) |
| `per_step_arrays.npz` | Compressed `steps`, `active_masks` (`uint8 [T_sel, N]`), `E_snapshots` (`float16 [T_sel, N]`) for all selective steps |
| `prompt.txt`, `seed.txt` | Reproducibility metadata |

# Token-Wise TeaCache Experiment (Wan 2.1 1.3B)

Runs the Token-Wise TeaCache prototype described in [`token_wise_teacache.md`](token_wise_teacache.md) on **Wan 2.1 T2V 1.3B** without modifying SGLang runtime source files.

## Submit

From the SGLang repo root on the cluster:

```bash
sbatch slurm/sem2/exploration/teaCache/experiment1/generate.sh
```

Defaults match `slurm/sem2/hsa/horse.json` and `slurm/sem2/exploration/token_teaCache/generate.sh`:
- Prompt: `"a horse galloping across an open field"`
- Seed: `42`
- Geometry: `480x832`, `81` frames, `16` fps (`21 x 30 x 52 = 32,760` latent patch tokens)
- Sampling: `50` steps, `guidance_scale=6`, `flow_shift=8`, separate CFG calls, 1x H100
- TeaCache: `use_ret_steps=true`, `thresh=0.08`, `start_skipping=5`, `warmup_steps=10`, `sens_start_step=2`, `s_min=0.001`, `s_max=1.0`

## Override Hyperparameters

Pass environment variables to `sbatch`:

```bash
# Skip early steps 2-4 spike when estimating sensitivity:
SENS_START_STEP=5 sbatch slurm/sem2/exploration/teaCache/experiment1/generate.sh

# Sweep threshold or fallback fraction:
TEA_THRESH=0.12 FULL_FALLBACK_FRAC=0.8 sbatch slurm/sem2/exploration/teaCache/experiment1/generate.sh
```

Supported overrides: `PROMPT`, `SEED`, `CFG`, `WARMUP_STEPS`, `SENS_START_STEP`, `TEA_THRESH`, `S_MIN`, `S_MAX`, `USE_RET_STEPS`, `START_SKIPPING`, `FULL_FALLBACK_FRAC`.

## Saved Outputs

Written to `$SCRATCH/sglang/outputs/sem2/exploration/teaCache/<job-id>/`:

| File | Contents |
| :--- | :--- |
| `token_teacache.mp4` | Generated video |
| `config.json` | Run configuration and TeaCache polynomial coefficients |
| `sensitivity.npz` | `s_raw` (unclamped mean), `s_clamped`, `s_samples` (`[num_pairs, N]`), `s_sample_steps`, `num_warmup_pairs` |
| `steps.csv` | Per-step `phase`, `mode` (`full`/`skip`/`partial`), `raw_rel_l1`, `delta_t`, `active_count`, `active_frac`, `E_mean`/`min`/`p50`/`p90`/`max`, `cond_ms`/`uncond_ms`/`total_ms`, `cond_vel_rel_change` |
| `per_step_arrays.npz` | Compressed `steps`, `active_masks` (`uint8 [T_sel, N]`), `E_snapshots` (`float16 [T_sel, N]`) for all selective steps |
| `prompt.txt`, `seed.txt` | Reproducibility metadata |

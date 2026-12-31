# Token-Wise TeaCache Experiment 5 (Periodic Full Refresh K=8, Separate Cond/Uncond)

Copy of `experiment3` where `cond` and `uncond` CFG branches maintain **separate sensitivity maps** (`s["cond"]`, `s["uncond"]`) and **separate per-token error accumulators / active masks** (`E["cond"]`, `E["uncond"]`).

Key design:
- **Warmup (steps 1–10):** Vanilla TeaCache skip/full scheduling stays shared across branches (`E_global` using the timestep modulation proxy `delta_t`), so both branches produce aligned full-compute pairs `p -> t`. Each branch computes its own velocity change and sensitivity sample (`s_cond`, `s_uncond`) independently.
- **Selective phase (steps 11–50):** On each step, `cond` and `uncond` each update `E[b] += s[b] * delta_t`, select their own active token indices `E[b] >= tau`, run their own sparse/skip/full forward pass, and reset only their own active tokens in `E[b]`.
- **Periodic full refresh (`K=8`):** Still shared at steps `18, 26, 34, 42, 50` (when `warmup_steps=10`), refreshing both branches' KV/residual caches and zeroing both `E["cond"]` and `E["uncond"]` without modifying sensitivity.

## Submit

From the SGLang repo root on the cluster:

```bash
sbatch slurm/sem2/exploration/teaCache/experiment5/generate.sh
```

Defaults:
- Prompt: `"a horse galloping across an open field"`
- Seed: `42`
- Geometry: `480x832`, `81` frames, `16` fps (`21 x 30 x 52 = 32,760` latent patch tokens)
- Sampling: `50` steps, `guidance_scale=6`, `flow_shift=8`, separate CFG calls, 1x H100
- TeaCache: `use_ret_steps=true`, `thresh=0.04`, `start_skipping=5`, `warmup_steps=10`, `sens_start_step=5`, `s_min=0.001`, `s_max=1.0`, `full_refresh_interval=8`

## Override Hyperparameters

```bash
# Match experiment3 1507443 threshold (0.08):
TEA_THRESH=0.08 sbatch slurm/sem2/exploration/teaCache/experiment5/generate.sh

# Disable periodic refresh:
FULL_REFRESH_INTERVAL=0 sbatch slurm/sem2/exploration/teaCache/experiment5/generate.sh
```

Supported overrides: `PROMPT`, `SEED`, `CFG`, `WARMUP_STEPS`, `SENS_START_STEP`, `TEA_THRESH`, `S_MIN`, `S_MAX`, `USE_RET_STEPS`, `START_SKIPPING`, `FULL_FALLBACK_FRAC`, `FULL_REFRESH_INTERVAL`.

## Saved Outputs

Written to `$SCRATCH/sglang/outputs/sem2/exploration/teaCache/experiment5/<job-id>/`:

| File | Contents |
| :--- | :--- |
| `token_teacache.mp4` | Generated video |
| `config.json` | Run configuration (`separate_cfg_accumulation: true`) and TeaCache polynomial coefficients |
| `sensitivity.npz` | `cond_s_raw`, `cond_s_clamped`, `cond_s_samples`, `uncond_s_raw`, `uncond_s_clamped`, `uncond_s_samples`, `s_sample_steps`, `s_sample_prev_steps`, `s_sample_deltas`, `num_warmup_pairs` |
| `steps.csv` | Per-step telemetry with separate `cond_*` and `uncond_*` mode, active count/frac, `E` quantiles, latency, and velocity change (plus mean `active_frac`) |
| `per_step_arrays.npz` | Compressed `steps`, `cond_active_masks`, `uncond_active_masks`, `cond_E_snapshots`, `uncond_E_snapshots` |
| `prompt.txt`, `seed.txt` | Reproducibility metadata |

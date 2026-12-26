# Experiment 8 — Can input changes guide token refreshes in Wan?

Run `sbatch generate.sh` from this directory on the cluster. Keep the sibling experiment4 directory for token_cache.py. One job runs six generations. PROMPT and SEED default to the previous horse prompt and 42. Wan2.1 T2V 1.3B uses 81 frames at 480 × 832, 16 fps, guidance 6, flow shift 8 and 50 denoising steps.

## Signals

For each token define d(a,b) = mean(abs(a-b)) / max(mean(abs(b)), 1e-8) over channels. Let x be the patch embedding, z its first-block layer normalization and M_t(x) the first block's norm1 with the current shift and scale.

| Case | Decision | Default threshold |
| --- | --- | --- |
| dense | Always run all tokens | — |
| raw | Accumulate d(x_t, x_previous) | 0.10 |
| normalized | Accumulate d(z_t, z_previous) | 0.10 |
| modulated | Accumulate d(M_t(x_t), M_previous(x_previous)) | 0.10 |
| same_timestep | Direct d(M_t(x_t), M_t(x_last_refresh)) | 0.10 |
| cfg_sigma | Experiment 4 historical guided error rate times elapsed sigma distance | 0.158489 |

The first three input policies update the previous feature every step and reset the accumulated score only for refreshed tokens. No global TeaCache polynomial is applied. Comparing normalized with modulated isolates the effect of modulation under accumulation. The same_timestep case also changes the reference and aggregation method, so differences between those two cases cannot be attributed solely to modulation.

Each policy uses 8 dense starting steps, 2 dense ending steps and maximum age 10. Both CFG branches use a shared mask with separate cached residuals and KV. All 30 blocks are eligible for sparse execution. As in Experiment 4, a single active token promotes one additional token to avoid Wan's singleton squeeze. This is logged in activity.csv.

These are pilot thresholds. Compare active_fraction and speedup_after_first before interpreting quality. Set REL_THRESHOLD for all input policies or individually override RAW_THRESHOLD, NORM_THRESHOLD, MOD_THRESHOLD, SAME_THRESHOLD and CFG_THRESHOLD. No fixed top-k selection or threshold search is performed.

## Inspecting results

The log prints the folder under `$SCRATCH/sglang/outputs/sem2/week0/experiment8`. Open comparison.mp4 to check ghosting, rider shape and leg motion. The original video.mp4 files are used to compute the metrics.

| Left | Centre | Right |
| --- | --- | --- |
| Dense | Raw | Normalized |
| Modulated | Same timestep | Historical CFG + sigma |

- summary.csv reports timing, error, memory, token age and refresh dispersion. Compare refresh_std and the 10th–90th percentile range alongside the heatmaps.
- heatmap.png contains the 21 latent frames in three rows of seven, read left to right. Each tile is a 30 × 52 token grid. Blue is zero refreshes, pale green is 25 and red is 50, including warmup and tail. spatial.csv records the exact counts at zero-based coordinates.
- ages.csv counts token-steps by cache age after the decision. Zero means refreshed now. steps.csv includes mean and maximum age per step. refreshes.csv contains the refresh histogram for cached cases.
- The temporary dense latent is removed on exit. No NPZ files are saved.

Run `python -B test_inputs.py -v` with CPU PyTorch, NumPy, Pillow, imageio and imageio-ffmpeg to test the scheduler and report generation. Rebuild a completed comparison with `python compare.py /path/to/job_folder`.

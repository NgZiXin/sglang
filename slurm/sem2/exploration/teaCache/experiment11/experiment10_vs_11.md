# Experiment 10 vs. 11

**Experiment 10 at threshold 0.08 gave the best speed–fidelity trade-off in this run.** It was 1.53 s faster than experiment 11 at the same threshold and matched the uncached video more closely.

Experiment 10 recalibrates sensitivity only after a full recomputation. Experiment 11 recalibrates each token whenever it is recomputed. Both force a full refresh every eight steps after warmup.

| Threshold | Method | Denoising time ↓ | Video SSIM ↑ | Spatial correlation ↑ | Sensitivity MAE ↓ |
|---|---|---:|---:|---:|---:|
| 0.04 | Vanilla TeaCache | 42.08 s | 0.901 | 0.598 | 0.183 |
| 0.04 | Experiment 10 | 36.30 s | 0.863 | 0.699 | 0.166 |
| 0.04 | Experiment 11 | 33.54 s | 0.841 | 0.587 | 0.174 |
| 0.08 | Vanilla TeaCache | 27.28 s | 0.847 | 0.394 | 0.278 |
| 0.08 | Experiment 10 | 23.50 s | 0.840 | 0.663 | 0.165 |
| 0.08 | Experiment 11 | 25.03 s | 0.833 | 0.495 | 0.211 |

- **At 0.04**, experiment 11 saved 2.76 s over experiment 10, with a 0.022 drop in SSIM.
- **At 0.08**, experiment 10 reduced denoising time by 13.8% versus vanilla TeaCache, with a 0.007 drop in SSIM.
- **At both thresholds**, experiment 10 tracked the uncached sensitivity maps more closely than experiment 11. More frequent recalibration did not improve accuracy here.

## Measurement notes

Denoising time sums steps 2–50 from `perf.json`, excluding step 1. The uncached run took 69.91 s. SSIM measures structural similarity to the uncached video, averaged over 81 grayscale frames.

Sensitivity metrics compare post-step maps with uncached adjacent-step estimates over steps 11–50, capped at 1. Spatial correlation averages per-step Pearson correlations across 32,760 tokens. MAE is the mean absolute error in token sensitivity.

These results cover one horse prompt, seed 42 and CFG 6. Runs used different commits and instrumentation, so timing differences need confirmation across repeated runs.

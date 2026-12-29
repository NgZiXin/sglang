# Experiment 35 — Whole-step TeaCache on Street

From the repository root run `sbatch slurm/sem2/week0/experiment35/sweep.sh`.
For a short comparison append `0.04 0.08`. A dense reference always runs first.

Same Street prompt, seed 42, 50 steps, CFG 6, shift 8 and 81 frames as Experiment 34.
Uses SGLang Wan 1.3B TeaCache with projected timestep embedding (e0), its native
polynomial, 5 initial full steps and no forced tail. The wrapper sets the
current CFG flag before the native reset check so step zero resets once.
Each branch reuses its own whole transformer residual on a skip.
No token selection, age trigger, periodic refresh or historical CFG signal.

| Threshold | Estimated full steps from saved e0 replay |
|---|---|
| 0.04 | 34 |
| 0.06 | 28 |
| 0.08 (default) | 23 |
| 0.10 | 20 |
| 0.12 | 18 |

Actual decisions can differ with numerical precision. Check summary.csv for
measured full steps, denoising time and speedup over dense. Each folder includes
video.mp4, refresh.svg and steps.csv. Compare visual quality at similar measured
time to Experiment 34 periodic_4 (47.15 s). Full-step share alone does not
measure runtime. The token experiments used 4 warmup and 2 forced final steps.

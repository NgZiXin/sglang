# Experiment 10 — Velocity signal smoke test

Submit `sbatch generate.sh` in this directory. Keep experiment4 alongside experiment10 for the sparse cache implementation. One job generates six videos sequentially, each exactly once. No threshold tuning, retries or separate diagnostic generation.

| Left | Centre | Right |
| --- | --- | --- |
| Dense | Historical CFG + sigma | Absolute velocity + step |
| Absolute velocity + sigma | Relative velocity + step | Relative velocity + sigma |

All five cached policies use the original starting threshold 0.158489, two full initial steps, two full final steps and no age limit. Absolute velocity change measures mean absolute drift in guided output since the last refresh. Relative change divides by the current mean absolute magnitude. The rate is extrapolated by step or sigma distance. The existing Wan scheduler and residual cache remain unchanged.

The default horse prompt, seed 42, 50 steps and 81 frames match the preceding experiments. The job log prints the result folder. Inspect comparison.mp4 for ghosting and rider coherence. Compare active_fraction and speedup_after_first alongside latent_rel_l1 and psnr_db in summary.csv. Since signal units differ, equal thresholds may lead to very different computation. Treat this as a first check of effectiveness.

Run `python -B test_velocity.py -v` for synthetic checks. The tests include an isolated CPU diagnostic which does not run in the Slurm job.

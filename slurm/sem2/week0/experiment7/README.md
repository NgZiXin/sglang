# Experiment 7 — Token F4 coherence

Run `sbatch generate.sh` in this directory. Keep the sibling experiment5 folder alongside it for the tested Wan cache hooks. One job generates six Wan2.1 T2V 1.3B videos with the same prompt and seed. Defaults match the Experiment 6 warmup-8 run with threshold 0.19410858992198154. PROMPT, SEED and REL_THRESHOLD can be overridden for the whole job.

All cached runs have 8 dense starting steps, 2 dense ending steps and 50 steps total. Blocks 1–4 run densely. Remaining blocks use one token mask for both CFG branches. A token last refreshed at step s is forced to refresh by s + max_age.

| Mode | Max age | Additional rule |
| --- | --- | --- |
| dense | — | All tokens at every step |
| control | 10 | Original relative F4 |
| age2 | 2 | At most one skipped step in a row |
| age4 | 4 | At most three skipped steps in a row |
| periodic5 | 10 | Full refresh at 13, 18, 23, 28, 33, 38, 43, 48 |
| spatial2x2 | 10 | Refresh all four tokens when any token in a nonoverlapping 2×2 tile triggers, independently per latent frame |

Find the results in `$SCRATCH/sglang/outputs/sem2/week0/experiment7/<job>_<suffix>/`. Open comparison.mp4 for synchronized playback at 16 fps.

| Left | Centre | Right |
| --- | --- | --- |
| Dense | Control | Age 2 |
| Age 4 | Periodic 5 | Spatial 2×2 |

Use each original video.mp4 for detail. Check the horse's legs, rider outline and motion across consecutive frames. The grid is re-encoded for viewing. The summary.csv measures the originals and includes actual timing, estimated block work, latent error, RGB MAE and PSNR. These metrics cannot establish perceptual quality. Each folder includes steps.csv and a refresh histogram for cached modes. The dense latent is temporary. No NPZ files are written.

This is a fixed-threshold comparison. Extra refreshes cost more computation. Compare block_fraction and speedup_after_first alongside visual changes before attributing a gain to synchronization. Age 2 alone requires at least 65.33% of dense block work with this schedule.

Run `python test_policies.py -v` with CPU PyTorch, NumPy, imageio and imageio-ffmpeg for synthetic verification. To rebuild the report and comparison video from complete outputs, run `python compare.py /path/to/job_folder`.

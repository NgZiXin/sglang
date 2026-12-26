# Experiment 5 — Token-wise F4 refresh

Does a token's change across the first four Wan blocks tell us when to refresh the remaining 26?

Run from this directory on the cluster with `sbatch generate.sh`. One job generates four videos sequentially using Wan2.1 T2V 1.3B, 50 steps, 81 frames at 480×832, CFG 6, shift 8 and seed 42. Override PROMPT and SEED through the environment.

| Mode | Refresh rule | Default threshold |
| --- | --- | --- |
| dense | Always run all blocks | — |
| global_relative | One relative L1 score for the entire conditional tensor | 0.158489 |
| f4_absolute | Mean absolute change per token over channels | 0.031623 |
| f4_relative | Relative L1 per token over channels | 0.158489 |

Every step computes the conditional front residual r = h4 − x. Compare r with the residual saved at the last refresh of each token. Relative L1 divides mean absolute change by mean absolute reference magnitude with a floor of 1e-8. The global rule takes the ratio of two tensor means. Refresh when the score exceeds the threshold. WARMUP=2 and TAIL=2 force full steps. MAX_AGE=10 forces a refresh at age 10.

Both CFG branches use the conditional mask with separate caches. Active queries attend to all keys and values, using cached entries for inactive positions. Inactive tokens use current h4 plus the saved h30 − h4 for their branch. Only refreshed positions advance their reference. The global mode is a DBCache-style baseline implemented here.

## Interpreting results

Find summary.csv under `$SCRATCH/sglang/outputs/sem2/week0/experiment5/<job>_<suffix>/`. Each mode also saves video.mp4, metrics.json, perf.json and run.log. The temporary dense reference latent is removed on exit. No NPZ files are written.

Compare global_relative and f4_relative first. REL_THRESHOLD controls both. ABS_THRESHOLD controls f4_absolute. The defaults are pilot values from Experiment 2. Equal thresholds can yield different refresh rates. Compare latent relative L1, RGB MAE and PSNR at similar denoising times across a threshold sweep before drawing conclusions.

active_fraction counts refreshes for blocks 5–30. block_fraction includes the four dense blocks and any singleton padding. With half the tokens refreshed and no padding, the work estimate is (4 + 26 × 0.5) / 30 = 56.7%. Use measured denoising time for speedup because this estimate excludes cache and indexing overhead.

## Checks

Run `python test_f4.py -v` with CPU PyTorch and NumPy for synthetic tests. Run `WARMUP=50 TAIL=0 sbatch --export=ALL generate.sh` for a full-refresh GPU comparison against dense generation.

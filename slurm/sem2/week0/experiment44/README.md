# Experiment 44 · RSS token caching

Run `sbatch generate.sh` here to reproduce the five warmup steps from the
RSS replay. Use `sbatch generate.sh 4` for four instead. Array indices 0, 1,
2 run Horse, Harp and Street. For one quick comparison use
`sbatch --array=0 generate.sh`. Each task generates dense and RSS videos
at seed 42, Wan 2.1 1.3B, 81 frames, 50 steps, CFG 6 and shift 8.

Experiment 43 used a sum of raw relative L1 changes in Wan e0. Here let
D(a,t) = sqrt(sum of squared e0_delta from steps a+1 through t).
Use the saved Experiment 19 increments for this exact timestep grid.
For a token refreshed at p and a, select it when the absolute guided error
measured at a using the residual from p, times D(a,t)/D(p,a), exceeds 0.10.
Only computed tokens update their sensitivity, branch KV and residuals.
A singleton gets one extra token to avoid a Wan shape issue. There is no
polynomial, forced tail, periodic refresh or age cap. Solver sigmas are unchanged.

Open report.html for the two videos, actual refresh graphs and timings.
summary.csv compares denoising time, peak allocation and final latent relative
L1. rss/selected.npy and rss/steps.csv record the actual decisions. Only the
dense final latent is saved for reference. The offline graph averaged two seeds
and omitted sparse attention feedback, so live fractions may differ.

Keep experiments 4, 12, 19 and 26 alongside this folder. Run
`python3 -B test_policy.py` with CPU Torch and NumPy for the policy checks.

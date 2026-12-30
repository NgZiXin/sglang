# Experiment 43 · Raw e0 sensitivity smoke test

Run `sbatch generate.sh` here. The array runs Horse (0), Harp (1), Street (2).
For just Horse use `sbatch --array=0 generate.sh`. Each task runs dense and
raw_e0 sequentially with the same Experiment 12 prompt, seed 42, Wan 1.3B,
81 frames, 50 steps, CFG 6 and shift 8.

The cache clock sums Experiment 19's raw adjacent e0 relative L1 increments.
They are fixed for this timestep grid. No polynomial or model fitting.
After five full steps, each token uses its last observed absolute CFG reuse
error times the ratio of elapsed to previous embedding distance. Refresh if
above 0.10. The shared Experiment 4 engine promotes a singleton to two tokens.
No forced tail, periodic full refresh or effective age limit. Active tokens
update both KV and whole-stack residuals. Inactive tokens keep both.
This tests the live sparse trajectory, including stale KV feedback.

Open report.html in each job directory. summary.csv compares time, work,
peak memory and final latent relative L1. raw_e0/steps.csv and selected.npy
record actual work. The dense run saves the final latent for comparison.
No extra reference forward passes during cached generation.
The earlier replay graph averages seeds 42 and 123, this pilot uses 42 only.

Requires sibling experiments 4, 12, 19 and 26. Run python3 -B test_policy.py
with CPU Torch and NumPy to check the clock and cache updates.

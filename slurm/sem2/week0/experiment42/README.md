# Experiment 42 · Does partial computation improve TeaCache?

Run `sbatch generate.sh` here. Array tasks 0 and 1 run Horse and Street respectively.
Each generates dense, native TeaCache 0.04, native TeaCache 0.08 and hybrid videos
in order. All use seed 42, Wan 2.1 T2V 1.3B, CFG 6, shift 8 and 50 steps.
Use `sbatch --array=1 generate.sh` for Street alone.

Both native baselines follow Experiment 35. Hybrid measures the adjacent relative
L1 of live projected timestep embeddings (e0) and applies Wan's native polynomial.
The first five steps are full. Afterwards add the increment once per step to both
sums. A full sum >= 0.08 takes precedence and resets both sums. Otherwise a
local sum >= 0.04 triggers partial selection and resets only the local sum,
even for empty or all-active masks. Otherwise reuse. No age cap or forced tail.
Full decisions must match the native 0.08 run for this prompt.

On partial steps select tokens where historical absolute CFG error scaled by
elapsed sigma / previous refresh sigma interval exceeds 0.10. This constant is
from the dense replay. Each token updates its own history on recomputation.
A single selected token gets an extra token chosen by age for Wan shape support.
Active queries use fresh active KV and the last full KV for skipped positions.
Only full steps update persistent KV. Full and partial steps write computed
residuals, reuse applies the latest residual to the current input. No repeated
partial event can precede the next full event at these thresholds.

Open report.html beside the four output folders. Compare hybrid against 0.08 for
quality recovered and against 0.04 for time saved. summary.csv reports measured
denoising seconds, speedup over dense, work fraction, peak allocation and final
latent relative L1. Inspect videos separately for visual fidelity. Hybrid steps.csv
logs both sums before reset, decision, active count and duration. Counts are
scheduled events, so inspect actual partial fractions. schedule.txt is an offline
reference only. Temporary full-size KV copies and CFG probes count toward timing.

Requires sibling experiments 4, 12, 19, 26 and the cluster environment.
Run `python3 -B test_hybrid.py` with CPU Torch and NumPy for the hook checks.

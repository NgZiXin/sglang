# Experiment 25 — Can the cached output head predict reuse error?

Run `sbatch slurm/sem2/week0/experiment25/generate.sh` from the checkout root.
One dense horse generation at seed 42. PROMPT and SEED can override these defaults.
The job writes to $SCRATCH/sglang/outputs/sem2/week0/experiment25/<job>_<suffix>/.

At step t with lag k, let a=t−k. Project today's input plus the saved residual
from a using today's output head, separately for each CFG branch. Combine signed
outputs by CFG before taking any absolute values. Call this cached prediction c.
The fresh guided output is v. All distances below are per-token mean absolute
differences over patch channels.

- signal measures c versus v(a). It requires no fresh transformer output at t.
- truth measures v(t) versus c. This is the local cost of reusing the residual.
- history is the same truth measured at a using a−k as reference.
- fresh_change measures v(t) versus v(a). It is an offline diagnostic only.

The extra head calls run after each dense forward for measurement convenience.
They do not affect generation. Gaps 1, 2, 4 and 8 share one generation.
The NPZ stores per-token scalars, steps and lags. No regression or sigma scaling.
The same-gap history is unavailable until step 2k+1. The summary compares
both methods only on steps with valid history. Steps.csv includes all available pairs.

Open refresh.svg for fractions exceeding the common 0.10 threshold.
That threshold is a diagnostic and the signal may need a different scale.
See summary.csv for within-step Spearman correlations and within_history for
the mean correlation in 20 groups of similar previous errors. A positive value
suggests the signal may add ranking information beyond history.
These fixed-gap measurements do not model asynchronous sparse generation.
Replot with `python3 slurm/sem2/week0/experiment25/analyze.py /path/to/measurements.npz`.

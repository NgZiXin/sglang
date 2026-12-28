# Experiment 24 — Does input direction predict velocity change?

Submit from the repository root with `sbatch slurm/sem2/week0/experiment24/generate.sh`.
One dense Wan 2.1 T2V 1.3B generation, horse prompt and seed 42 by default.
Set PROMPT or SEED to override. No caching decisions, fitted models or sigma normalization.

Results go to `$SCRATCH/sglang/outputs/sem2/week0/experiment24/<job>_<suffix>/`.
The directory contains video.mp4, measurements.npz, steps.csv, summary.csv and run metadata.
To repeat analysis run `python3 slurm/sem2/week0/experiment24/analyze.py /path/to/measurements.npz`.

## Signals available before attention

For each token, raw is the first block input and mod is its timestep-modulated norm1 output
on the conditional branch. Let d(t) = x(t) − x(t−1) for either input.

- relative is mean absolute d(t) divided by mean absolute x(t−1).
- turn is 1 − cosine(d(t), d(t−1)). Straight, perpendicular and reversed give 0, 1 and 2.
  Zero motion makes direction undefined. The CSV compares all signals on the same valid tokens.
- second is mean absolute d(t) − d(t−1), with subtraction before absolute value.
  A speed change alone can produce a large second difference.

## Targets measured after the forward pass

Velocity is the signed CFG combination of the two projected patch outputs before unpatchifying.
velocity_change is mean absolute velocity difference from the previous step. velocity_relative
divides it by current mean absolute velocity. cfg_mae compares fresh output with one-step residual
reuse under the current input and output head, combining signed CFG differences before taking
absolute values. The extra head calls have no effect on generation. Ignore timing for speedup.

The NPZ holds per-token scalars for steps 3–50 and the previous value of each target.
The first two steps establish the two input differences. The default grid is 21 × 30 × 52.
No full hidden-state sequences are written. Sigmas are saved as metadata only.

Start with summary.csv, target velocity_change, phase all. Compare mod_turn and mod_second
against mod_relative, the corresponding raw signals and history (the previous target).
rho is mean within-step Spearman correlation. within_history averages correlations within
20 groups sorted by the previous target. within_history_and_mod uses 10 history groups, each
split into 10 by current mod_relative. This checks for information beyond both history and
movement magnitude. Groups are approximate controls, not a prediction model. NaN means
undefined or inapplicable. Early, middle and late cover steps 3–10, 11–42 and 43–50.
One dense run tests associations only. It cannot establish sparse generation quality.

# Experiment 2 — Predicting when to refresh one token

From slurm/sem2/week0/experiment2 on the cluster, submit one job.

    sbatch generate.sh

One job runs one dense Wan2.1 1.3B trajectory on a single H100.
The default is the Experiment 1 horse prompt and seed 42. Override PROMPT
and SEED via the submitting environment. The run uses 50 steps, shift 8,
guidance 6, 81 frames, 480x832 and separate CFG calls. No calibration,
second trajectory or NPZ writes. The job logs its output folder under
$SCRATCH/sglang/outputs/sem2/week0/experiment2/<job-id>. It contains
runs.txt, dense.mp4, sigmas.csv and the three tables below.
For a CPU test with PyTorch and NumPy, run

    python3 -B test_timing.py -v

## What to compare

Start with sweep.csv at tolerance 0.10. For each signal, vary trigger to
find the lowest recomputation fraction under the same unsafe reuse limit.
Exclude rows with undefined unsafe_reuse (no tokens reused). Compare
cfg_step and cfg_sigma at gap 4 against age and sigma. At F1 through F8
also compare against front_abs and front_rel. For each chosen row match
front, signal, gap, tolerance and trigger in timing.csv to inspect early
and late refreshes. Report the achieved reuse risk as grid spacing varies.
Validate any selected operating point on a separate trajectory.

F0 is the Experiment 1 whole-stack cache. Increasing front depth changes
the remaining cached blocks, so each front has its own ground truth. Dense
front computation is not included in the reported token fraction. No back
blocks, token scheduling, sparse execution or quality/speed measurement.

## Measurement

For each front depth n=0..8, let X be the input to block 1, F the output
after n blocks (X for F0), M the final block output minus F, and P=F-X.
At each anchor a=9..40, compare the dense output at t=a+1..a+10 with
the current output head applied to F(t)+M(a). Run both CFG branches and
compute per-token channel MAE after guidance. The first error strictly
above the tolerance is the first required refresh. Matched anchors ensure
32 windows per token and equal coverage for all signals and history gaps.

* age and sigma are elapsed steps and absolute scheduler sigma distance.
* middle_step and cfg_step extrapolate the conditional absolute change in
  M or the prior guided reuse error at a using a-g as cache. Multiply by
  (t-a)/g, for g in 1, 2, 4, 6, 8.
* middle_sigma and cfg_sigma use the same historical values multiplied by
  abs(sigma[t]-sigma[a])/abs(sigma[a]-sigma[a-g]).
* front_abs uses the conditional per-token mean absolute change of P
  from a to t. front_rel divides by mean absolute P(a), floored at 1e-8.
  No front signal exists at F0. Gap 0 marks signals independent of history.

All signals are causal. Future middle outputs supply evaluation labels only.
The ground-truth tolerance is an absolute CFG MAE from 0.06 to 0.20 in
steps of 0.02. The trigger is a separate threshold in raw signal units.
Both crossings use strict greater-than. For example, age trigger 3 means
refresh at age 4, regardless of the chosen ground-truth tolerance.

Fixed grids use integers 0 through 10 for age, zero and 31 log-spaced
values from .001 to 1 for sigma. The other grids use 31 log-spaced values
plus -1 (refresh all), 0 and infinity (reuse all). Relative front spans
1e-5 to 10, absolute front 1e-5 to 100, historical middle 1e-4 to 1000,
historical CFG 1e-4 to 100. No labels are used to choose these grids.

## CSV definitions

* estimates.csv (214 rows). Raw Pearson and tie-aware Spearman. Temporal
  correlations average over individual token/anchor windows across ages.
  Spatial correlations average over anchor/age maps across tokens.
  Constant vectors are excluded with valid counts. Strictly increasing
  age signals share temporal ranks, so check the decision metrics too.
* timing.csv (56,408 rows). At each raw trigger and CFG tolerance, exact,
  early, late and both_censored partition the windows. A token still below
  or at threshold after ten steps is right censored. One observed crossing
  suffices to determine early vs late. within_one_observed and mae_observed
  use windows where both crossed. capped_mae encodes no crossing as 11.
  late_given_cross uses actual crossings only.
* sweep.csv (56,408 rows). Each token at each age is a separate decision
  with the same original anchor. Refresh when the raw score exceeds trigger.
  unsafe_reuse is the fraction of reused tokens exceeding tolerance.
  remaining_mae averages true error over all decisions after assigning zero
  error to refreshed tokens. These isolated decisions include ages after
  first crossing. No asynchronous feedback.

Overlapping windows are dependent. A single trajectory is exploratory.

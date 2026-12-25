# Does token input drift predict Wan residual reuse error?

From the SGLang root on the cluster, run

    sbatch slurm/sem2/exploration/token_teaCache/generate.sh

Uses the sem2 horse prompt, seed and Wan2.1 1.3B settings (81 frames, 480x832,
50 steps, guidance 6, shift 8). Override PROMPT and SEED in the submitting
environment for repeat runs. One GPU, batch one, separate CFG calls, eager
dense inference only. No runtime source edits. The job prints its output path
under $SCRATCH/sglang/outputs/sem2/exploration/token_teaCache/<job-id>.

## Read summary.csv first

Filter to branch=cfg, target=mae, refresh=0.25. Compare mod vs raw for lag 1
and 4. Results average within-step statistics equally across steps. Inspect
steps.csv for early/late failures. Step 1 initializes history.

* spearman ranks token scores against token errors within the same step.
  A constant vector yields NaN and is excluded from the mean.
* recall measures how many of the highest-error tokens the score selects
  at the same budget. Random expectation is random_recall.
* error_removed is the fraction of summed token error eliminated if selected
  tokens get their exact dense outputs. Compare with random_recall (also the
  expected random error fraction removed) and oracle_removed (select by true
  error). Ties use expected membership. If oracle barely beats random,
  localization has little benefit at that budget even with perfect ranking.
* neighbor_lift compares adjacent spatial co-selection with independent
  selection in the 21x30x52 token grid. mask_overlap is the fraction of the
  previous step's selections retained. These describe predicted masks.
* Check multiple prompts and seeds before choosing a policy. Favor signals
  that consistently beat random and close the gap to oracle at both lags.

## Measurement

This checkout's Wan TeaCache uses a shared time embedding. For token scores
we instead hook the first block's norm1 input (raw) and output (mod).
For each token, sum mean(abs(new-old))/max(mean(abs(old)),1e-8) over
the last lag adjacent transitions along the dense trajectory. No global
TeaCache polynomial is assumed to transfer. Each NPZ stores only scalar
maps per token in flattened time, height, width order.

Let R = last block output - raw. residual_rel measures relative L1 between
current and lagged R using lagged R as denominator. mae compares dense
projected output with the current output head applied to raw + lagged R,
averaged over channels within each patch. CFG combines the two branches
before measuring absolute error and uses the conditional input score as a
shared mask. The output head operates independently on tokens.

These are fixed-age counterfactuals. No sparse attention, asynchronous resets,
trajectory feedback, speedup or video quality changes are measured.
dense.mp4 is the unchanged reference. Changing geometry or step count also
requires adjusting the analysis arguments.

    python3 analyze.py /path/to/job --steps 50 --grid 21 30 52
    python3 -B test_token.py

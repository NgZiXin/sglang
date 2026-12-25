# Experiment 1 — Do tokens need different refresh intervals?

From this folder on the cluster, run one Wan2.1 1.3B dense inference trajectory.

    sbatch generate.sh

Default horse prompt, seed 42, 50 steps, guidance 6, shift 8, 81 frames at
480x832. Override PROMPT and SEED in the submit environment. Optional
`bash sweep.sh` submits six jobs (three prompts by two seeds including
the horse baseline). Each job writes a video, prompt, seed and analysis CSVs
under $SCRATCH/sglang/outputs/sem2/week0/experiment1/<job-id>. No NPZ writes.
Use one GPU and separate CFG calls. CPU tests use NumPy and PyTorch.

    python3 -B test_intervals.py -v

For existing full-stack historical NPZ files, evaluate residual reuse only.

    python3 intervals.py /path/to/1437735 --out /path/to/results

## Measurement

Cache at step a. Measure token-wise channel MAE of the guided projected
output against the dense prediction at steps a+1 through a+10.
Keep the first age with error strictly above tolerance, even if it falls
back below later. Safe length = first crossing age minus one. A token that
never crosses is right censored and recorded as 10 (at least 10 safe
reuses). Every anchor has equal follow-up, so 50 steps yield anchors 1–40.
Absolute tolerances 0.05, 0.10, 0.20, 0.30 and 0.50 are exploratory, not
perceptual thresholds. Override HORIZON and space-separated TOLERANCES
for new runs or use --horizon and --thresholds for offline runs.

For each CFG branch, add the cached full-stack residual to the current
patch embeddings and apply the current output head (F0B0). Compare the
resulting guided prediction with the dense prediction. The CSV mode column
always reads residual to preserve compatibility with earlier results.

This measures isolated reuse on dense trajectories. No predictor, sparse
inference, scheduler changes, stale KV or accumulated latent drift.

## Interpretation

1. Look at summary.csv and anchors.csv. different_pair_share is the
   probability that two distinct tokens at the same anchor have different
   capped safe lengths, averaged equally over anchors. Inspect immediate
   crossings and censoring first. Large fractions at either boundary limit
   resolution. first_at_k is a token count. Percentile columns are safe lengths.
2. distance.csv groups pairs of anchor steps by distance. changed and
   change_ge2 are fractions of tokens whose capped safe length changes
   at all or by at least two steps. Spearman uses midranks. For each pair
   of anchors, compare token pairs strictly ordered at both anchors.
   reversal_rate is the fraction of these comparisons where the earlier
   expiring token switches identity. An order-preserving global shift alone
   cannot reverse a pair. Check comparable_share for excluded ties.
   Rates pool strict pair counts, other metrics average over anchor pairs.
   pairs.csv contains each anchor pair and its counts. Undefined values are NaN.
   Overlapping windows are dependent. Reversals can include noise around
   thresholds. They do not establish a quality or speed advantage for dynamic scheduling.

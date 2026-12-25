# Predicting future Wan cache sensitivity from previous full steps

Run from this directory. For one horse video use the same 50-step settings
as the parent experiment. The second command is an optional six-job sweep
of three prompts and two seeds, including the default horse run.

    sbatch generate.sh
    bash sweep.sh

Each job logs its own output folder under
$SCRATCH/sglang/outputs/sem2/exploration/token_teaCache/historical.
The folder contains prompt, seed, dense video, 445 token-map NPZs and
history/{summary,steps}.csv. Allow about 0.5 GB per run plus video.
For a custom run set PROMPT and SEED in the environment before submission.

## Offline analysis with NumPy

    python3 history.py /path/to/1437176
    python3 history.py /path/to/new/job --matched --out /path/to/matched
    python3 -B test_history.py

The default output is a history subdirectory under the supplied capture.
Use a separate --out for each variant. Keep the parent analyze.py for
tie-aware ranking utilities. Legacy files support lags and gaps 1 and 4
and lack absolute residuals. New files support any --lags or --gaps
between 1 and 10. Defaults use all captured lags and gaps 1, 4 and 8
where available. --matched fixes the earliest anchor across gaps.
Set --fraction 0.25 to change the diagnostic top set from 10% to 25%.

## Interpretation

For each possible last full step a, compare the earlier full step a-gap
to a. Forecast CFG output MAE if at step a+lag we reuse the whole-stack
residual from a. E.g. gap 4 and lag 2 compares steps 1 and 5 to predict
error at 7, then slides all three indices forward by one. No measurements
of intermediate block outputs between a and a+lag enter the predictors.

* cfg_mae is the historical error at a from passing the older residual
  plus the input at a through the output head at a, then applying guidance.
  Computing this online requires an extra head evaluation per CFG branch.
* cond_residual_abs and cond_residual_rel measure channel-mean absolute
  residual differences on the conditional branch. Relative divides by
  the earlier residual's mean magnitude, floored at 1e-8.
* input sums adjacent relative raw embedding changes after a through
  a+lag. This assumes patch inputs are available at skipped steps.
* +input averages the two within-step token ranks equally, then reranks.
  No coefficients are trained on the target.

Compare mean within-step Spearman first. Recall is the overlap of predicted
and true highest-error tokens. error_removed is their share of total error
under ideal exact replacement, bounded by oracle_removed. Random selection
has expected recall and error share equal to random. Constant maps have
undefined correlation and are excluded from valid_rho. Compare signals
on the same lag and gap and check consistency across videos and seeds.
These are overlapping dense-run forecasts. They do not measure trajectory
drift, sparse attention, speedup or final video quality.

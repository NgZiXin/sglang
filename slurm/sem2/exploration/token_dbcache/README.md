# Does a fresh DBCache front residual improve token selection?

From this folder on the cluster, choose one of the following.

    sbatch generate.sh
    BACK=2 sbatch --export=ALL generate.sh
    bash sweep.sh

The first command runs the horse prompt with seed 42, F1 through F8 and B0
in one dense Wan2.1 1.3B run. The second tests B2 by actually replaying the
last two blocks for each candidate. This costs extra compute. The sweep
submits six jobs (three prompts times two seeds), including the default
horse run. Set PROMPT and SEED for a single custom job. Use eager single-GPU
inference, separate CFG branches, no block offload or other caching.
The Slurm log prints the job folder under
$SCRATCH/sglang/outputs/sem2/exploration/token_dbcache. Default runs keep only a rolling window
of maps in memory and write the CSVs, reference video and run metadata.
For offline reanalysis, submit with DB_SAVE_NPZ=1 sbatch --export=ALL generate.sh
to retain 229 NPZ files (about 1.2 GB).

## Read analysis/overall.csv first

Filter target=cfg_mae. Within each front depth compare past_cfg_mae,
front_abs, front_rel, front_abs+past_cfg_mae and front_rel+past_cfg_mae.
Positive delta_recall and delta_error_share indicate incremental benefit
over the named reference. Each blend uses its own history-only reference.
Single signals use past_cfg_mae. Check analysis/summary.csv for each gap and
lag, then analysis/steps.csv for the denoising phases. Compare B0 and B2
by matching front depth, prompt, seed and timing. The mean_error column
also shows how changing the boundary changes the difficulty of prediction.

All three files average metrics computed within individual token maps
(or report each map in steps.csv). Spearman measures ranking quality.
Recall is overlap of the predicted and actual highest-error sets. Both
random baselines equal the selected fraction. error_share is the fraction
of total target magnitude at the selected positions. oracle_share selects
directly by true magnitude. Neither measures actual sparse recomputation,
especially for B2 where back-block attention mixes positions. Constant maps
give undefined Spearman. Ties at a cutoff receive fractional membership.
Sample counts include overlapping windows and repeated targets across gaps.

## Timing and signals

Let a be the most recent full step, g the gap from the previous full step,
and t=a+lag the forecast step. Historical gaps g are 1, 2, 4, 6 and 8.
Prediction horizons (lag) are 1, 4 and 8. Each run covers 120 combinations
of front depth, historical gap and prediction horizon.
Default matched anchors are 9 through 42, giving 34 examples per combination.
For a=10, g=4 and lag=8, the history compares 6 to 10. The current front
compares 10 to 18. No intermediate full steps enter this forecast.

For input X, front output F and pre-back hidden state H, define
front residual P=F-X and middle residual M=H-F. Per-token absolute change
is channel-mean absolute difference. Relative change divides by the older
residual's channel-mean magnitude, floored at 1e-8.

* front_abs and front_rel compare P(t) and P(a).
* past_middle_abs and past_middle_rel compare M(a) and M(a-g).
* past_cfg_mae measures historical output error at a using M(a-g).
* Each fresh score is also combined with each historical score by equal
  weighting of within-map ranks, then reranking. No fitted weights.
* middle_abs targets change between M(t) and M(a). cfg_mae targets output
  error when F(t)+M(a) passes through the current back blocks and projected
  head, compared with the dense prediction after CFG (scale 6). Front and
  middle maps use the conditional branch. CFG uses both branches.

These are counterfactuals along a dense trajectory. No cache is applied to
generation. This estimates predictive value before implementing sparse
attention. Legacy TeaCache files cannot supply the missing block boundaries.

## Repeat analysis or run tests

The analyze.py commands require saved NPZ files. Tests need no prior run.

    python3 analyze.py JOB_DIR --fraction 0.25 --out JOB_DIR/top25
    python3 analyze.py JOB_DIR --all-anchors --out JOB_DIR/all
    python3 -B test_db.py -v

Analysis uses NumPy. The CPU capture test also needs PyTorch. --all-anchors
includes every valid pair, so coverage differs across gaps and lags.

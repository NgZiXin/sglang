# Experiment 11 — One-step token demand for a galloping horse

Run `sbatch generate.sh` here on the cluster. One job runs one dense generation of “a horse galloping across an open field” (seed 42, Wan2.1 T2V 1.3B, 50 steps, guidance 6, shift 8, 81 frames at 480 × 832). No NPZ files are saved.

## Outputs

- Open budget.html to compare the measured fraction of tokens exceeding the tolerance against predictions. Start with step+mod at 0.10.
- horse/budgets.csv contains measurements and raw signals. horse/video.mp4 is the dense reference. The extra diagnostic work affects timings.
- primary.csv summarizes results at tolerance 0.10. summary.csv covers all tolerances. predictions.csv gives the rolling estimates. denoise_step is the step number and step is the prediction using only the index.

## Measurement

Only the immediately preceding residual is considered. At step t evaluate the current output head on the current patch embedding plus the previous whole-stack residual. Combine both CFG branches. Compare the result with the actual dense guided output using mean absolute error across each token's patch channels. The measured demand is the fraction of tokens exceeding 0.06, 0.10, 0.14 or 0.18. The counterfactual projections never enter the solver. The first two steps initialize history and the last two are excluded. There are 46 observations per tolerance, steps 3–48.

raw, mod and f4 are global relative L1 changes of the patch input, first block's modulated norm1 output and four-block residual respectively, with the previous tensor magnitude as denominator. F4 requires four dense blocks online. sigma_step is the change in noise level. hist_mean and hist_fraction summarize the previous observed per-token CFG reuse errors scaled by the ratio of current to previous sigma gaps. hist_direct takes that fraction as the budget without fitting.

raw_pearson measures the descriptive relationship over all 46 steps. For offline budget estimates, fit a standardized linear ridge model on earlier dense observations only, using penalty 0.01 and clipping predictions to [0,1]. Begin scoring after eight observations, on steps 11–48. This is an analysis window inside the single dense run. No additional generations are required. constant is the running mean. A positive gain_pp means lower mean absolute budget error than the named reference in percentage points. Compare step+mod with step and hist_fraction+mod with hist_fraction. This single-trajectory analysis cannot establish prompt generalization or sparse video quality.

Run `python -B test_budget.py -v` for local checks with CPU PyTorch and NumPy. Rebuild the interactive chart and metrics with `python analyze.py /path/to/job_folder` from horse/budgets.csv.

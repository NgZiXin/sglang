# Experiment 12 — Does current F4 information help when historical CFG is stale?

Run `sbatch generate.sh` from this directory. One H100 job generates one dense Wan2.1 T2V 1.3B video (horse prompt, seed 42, CFG 6, 50 steps, flow shift 8, 81 frames at 480 × 832). PROMPT and SEED are optional overrides. The Slurm log prints the output folder. There is no threshold sweep or sparse video generation.

## Six prompts with paired seeds

Use `sbatch suite.sh` for the extended study. The original `sbatch generate.sh` remains a single horse run. Both use the same capture_case.sh. The suite runs one job with sequential captures. Each of the six prompts in prompts.tsv uses seeds 42 and 123, giving 12 dense trajectories with no threshold search. Expect roughly 3 GiB of NPZ data plus videos and logs. The Slurm log prints the output folder.

The suite checks for the original horse/42 measurements.npz at the Experiment 12 scratch root or one directory below it. It only imports an exact SHA-256 match. If the file is elsewhere on the cluster, set HORSE_ARCHIVE to its absolute path before submission. When no matching file is available and no override is set, it generates horse/42 too. Each case has its own prompt_id/seed folder. The default asynchronous threshold is 0.158489 and evaluation tolerance is 0.10. The two dense starting and ending steps and uncapped refresh intervals are unchanged.

Start with findings.csv. Every gain is in percentage points. Positive values favour the method named in the metric. Check positive_runs out of 12 and positive_both_seeds out of six. Each trajectory has equal weight. The seeds are paired replications of each prompt.

- combined_gain_pp measures how much adding F4 to historical CFG reduces asynchronous budget MAE.
- incremental_f4_gain_pp adds F4 to a baseline using historical CFG fraction, current sigma gap and mean token age. These two extra features require no dense front blocks.
- early_hist_advantage_pp compares historical CFG with F4 on steps 11–38. late_f4_advantage_pp compares F4 with historical CFG on steps 39–48. The split was chosen after the original horse run and is now held fixed.
- hist_rank_advantage_pp measures the historical CFG advantage in recall at the same oracle token count over adaptive steps 3–48.
- per_run.csv uses the original expanding fit for steps 11–48. paired_seeds.csv gives changes from seed 42 to 123. intervals.csv and interval_summary.csv use the common fixed-interval windows. saturation_pct counts the percentage of steps where every token was predicted unsafe.
- heldout.csv fits a frozen mapping using all steps 3–48 of the other five prompts, excluding both seeds of the test prompt. Evaluation covers steps 11–48 for comparison with the rolling fits. This tests transfer across prompts on dense replay, not live sparse quality or speed.
- runs.csv tracks completed cases. For CPU-only reanalysis with NumPy, run `python suite.py /path/to/suite_folder` after copying the full suite including prompts.tsv. It rewrites default analysis CSVs. The --generate flag is only for cluster use with the generation environment active. It reuses existing measurements in that suite directory after checking metadata.

Run `python -B -m unittest -v test_replay test_suite` for all local tests.

## Reusing the archive

Default analysis covers intervals 1, 2, 4, 6, 8 and 10 plus an asynchronous replay. To change the intervals or replay policy after the job finishes, use NumPy and Python 3.10+ on CPU.

    python analyze.py /path/to/measurements.npz --intervals 1 3 5 7 10 --previous-gap 2 --threshold 0.158489 --tolerance 0.10 --out alternate

The default output is analysis/ beside the archive. Choose a different --out to keep earlier CSVs. No Wan installation or GPU is required for replay.

## What is measured

At every step t, apply the current output head to the current input X(t) plus the whole-stack residual saved at each earlier step a. Compare the guided result with the fresh guided output, taking mean absolute error over channels per token. Both predictors target the same whole-stack reuse error. These extra projections do not enter the scheduler. The F4 feature is the conditional fourth-block output minus X. Its global relative drift is the ratio of the sums of per-token absolute changes and reference magnitudes. Spatial ranking uses the individual ratios.

- Fixed intervals are sliding comparisons. At t use anchor a = t − interval and earlier refresh p = a − previous_gap. Historical CFG predicts error(a,p) × (sigma[a] − sigma[t]) / (sigma[p] − sigma[a]). Change --previous-gap to test nonadjacent historical observations. Each interval plus previous gap must be at most 47.
- Asynchronous replay initializes all tokens at steps 1 and 2. It refreshes when historical CFG exceeds --threshold, without a maximum age. Only selected tokens update their anchors and rates. A singleton refresh also selects the next token cyclically as in Experiment 9. Steps 49 and 50 are reserved as dense tail steps. F4 observes each token's actual anchor on the same simulated schedule. It does not influence these decisions.
- The oracle budget is the fraction with true token error above --tolerance. The scheduler threshold and evaluation tolerance are independent. For spatial comparison each method gets exactly the oracle number of tokens. Selection statistics average over ties at the boundary.

## Reading the results

Start with analysis/summary.csv. Compare window=common for identical step windows across intervals, and window=all for every eligible observation. With defaults, the common window covers steps 12–48 and rolling budget scores cover steps 20–48.

- hist_direct_all_mae_pp uses the uncalibrated historical fraction over the whole window. The other budget metrics use the same scored rows after eight initial observations. hist_fraction is direct, hist_fit and f4_fit use individual signals, combined uses both. All fits use standardized linear ridge regression (penalty 0.01) trained only on earlier rows of the same replay. Positive f4_gain_pp means adding F4 lowered budget MAE relative to fitted history. under_pp measures average budget shortfall including zeros. Very long gaps may have insufficient rows to fit and show NaN.
- hist_recall and f4_recall measure recovery of tokens exceeding tolerance. removed is the fraction of total local error eliminated under perfect refresh. remaining_mae is the predicted residual error per token. Zero-demand rows contribute to remaining MAE but not to recall or removal averages.
- steps.csv records signals, predictions and spatial metrics for each step. async_ages.csv groups the asynchronous trajectory by actual token staleness before each decision. missed counts tokens over tolerance left inactive by that policy.

## File layout and limitations

measurements.npz uses numeric arrays and string metadata readable with numpy.load(..., allow_pickle=False). step and anchor are one-based arrays for all 1,225 ordered earlier–later pairs. cfg_mae and f4_delta have shape [1225,32760]. f4_norm is the reference magnitude at each step [50,32760]. Flattened tokens follow frame, height, width order. grid, sigmas, prompt, seed, guidance and version are included. The float32 arrays occupy about 312 MiB before compression. Full residuals remain in GPU memory during capture only. At BF16 the stored histories alone take about 14 GiB in addition to model and workspace memory.

This is a dense-trajectory counterfactual. Offline fits see past dense targets for evaluation. The asynchronous decision policy never uses hidden errors from skipped positions. Stale attention interactions and trajectory divergence are excluded. F4 would cost four dense blocks in live use. Timing includes diagnostic work and cannot establish sparse inference speedup.

Run `python -B test_replay.py -v` with CPU PyTorch and NumPy for synthetic verification.

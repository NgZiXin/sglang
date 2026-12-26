# Experiment 10 — Dynamic velocity-based token refresh

Submit `sbatch generate.sh` from this folder on the cluster. Keep the sibling experiment4 directory for token_cache.py. One H100 job runs 7–37 generations, including a clean dense reference, one to seven trials for each of five policies, and a separate fully active diagnostic. The Slurm log prints the folder under `$SCRATCH/sglang/outputs/sem2/week0/experiment10`. Per-generation logs are in run.log.

The default horse prompt and seed 42 can be overridden through PROMPT and SEED. Wan2.1 T2V 1.3B uses 50 steps, flow shift 8, guidance 6 and 81 frames at 480 × 832. Every cached trial computes all tokens on steps 1–2 and 49–50. Steps 3–48 have no age limit. A token can remain inactive for all 46 adaptive steps. Age is recorded for analysis. If exactly one token triggers, the next token cyclically also runs to avoid Wan's singleton squeeze.

## Scheduling

The HSA paper (2605.06892v1, Appendix B, Eq. 7) measures relative velocity change against the current velocity magnitude. This experiment uses that signal online. It keeps the configured Wan solver, whole-stack residual reuse and per-layer KV caches. It does not reproduce HSA's fixed group assignment or cached-velocity Euler integration.

For a refreshed token, form guided velocity v = uncond + 6 × (cond − uncond) from projected patch outputs. Only fresh positions advance their velocity reference. The absolute signal is mean(|v − v_previous_refresh|) over channels. The relative signal divides by max(mean(|v|), 1e-8). Divide the observation by elapsed steps or elapsed sigma distance between those two real refreshes. At each future step, multiply the saved rate by the distance since the latest refresh and refresh if the prediction exceeds the trial threshold. A zero rate may persist until the tail.

The historical CFG control extrapolates measured guided residual reuse error over sigma distance using the same schedule as Experiment 9. Its threshold is independently searched here. The velocity policies avoid the extra stale projection.

## Matched trials and video layout

All five searches start at 0.158489 and target 40% active tokens averaged over all 50 steps, including warmup and tail. Double or halve the threshold until bracketed, then interpolate in log space. Stop within one percentage point or after seven trials. Select solely by distance to the target. Compare matched, gap_pp and actual timing before drawing conclusions. A miss still appears in summary.csv. Tuning on this prompt does not establish generalization.

| Left | Centre | Right |
| --- | --- | --- |
| Dense | Historical CFG + sigma | Absolute + step |
| Absolute + sigma | Relative + step | Relative + sigma |

Inspect comparison.mp4 for motion artifacts and summary.csv for timing, errors, memory and refresh statistics. The selected folders include original videos, heatmap.png, spatial.csv, frame_activity.csv, refreshes.csv for cached cases, ages.csv and steps.csv. All attempts are retained under trials/ with trials.csv. thresholds.json lists the selected thresholds. No NPZ files are written. The temporary reference latent is removed on exit.

## Shared dense diagnostic

The final probe computes all tokens on all steps and records guided velocity changes and one-step historical CFG reuse errors on the same trajectory. Check probe/metrics.json for its final latent deviation from the clean dense reference. This run is excluded from speedup calculations.

For each decision step 3–48, the diagnostic extrapolates the previous two dense steps over one interval using each selected threshold. The current dense reuse error serves only as the next-error target. This compares policies at identical cache age, independent of sparse feedback.

- signal_summary.csv averages per-step results. probe/signal_steps.csv retains individual decisions by step and policy.
- correlation_cfg is the spatial Pearson correlation with historical CFG. overlap_top25_cfg measures intersection divided by the top quarter size. Stable order breaks boundary ties.
- agreement_cfg includes both refresh and reuse. jaccard_cfg compares positive selections only. Undefined values are omitted from means.
- recall_top25_next measures recovery of the largest next-step residual reuse errors. A random selection expects 25%. Step and sigma rankings coincide within a single equal-age step, although their threshold decisions can differ. mae_next is omitted for relative scores because they have different units.

Run `python -B test_velocity.py -v` with CPU PyTorch, NumPy, imageio, imageio-ffmpeg and Pillow for synthetic tests. Rebuild a completed comparison with `python compare.py /path/to/job_folder`.

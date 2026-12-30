# Experiment 41 · Which cache error degrades the video?

From this folder run `sbatch generate.sh`. The array launches Horse (0) and Street (1).
Each job runs four videos sequentially with seed 42, Wan2.1 1.3B, 50 steps, CFG 6 and shift 8.
Use `sbatch --array=1 generate.sh` to rerun Street alone. Open each job's report.html locally.

* Dense gives the independent reference trajectory.
* A (original) runs Experiment 26 historical CFG with sigma distance, alpha 0.5,
  lambda 0.023, four warmup steps and two dense tail steps. No additional refresh or age cap.
* B (perfect_kv) computes every layer densely and updates the final residual only
  for A's active positions. The remaining positions use their own last refreshed
  residual plus current input, then the current head. This leaves direct error.
* C (perfect_output) runs A's sparse attention with its own KV history, then inserts
  the dense CFG predictions at skipped positions before the solver update.
  This leaves indirect error, including sparse execution numerical differences.
  The inserted predictions never update skipped KV.

B and C replay original/selected.npy exactly within each prompt. Each variant runs its
own solver from identical noise. The extra dense pass at each step uses that variant's
input and never commits cache updates. Each steps.csv has post-step latent error
against dense and, for cached runs, same-input CFG MAE and relative L1
(sum of absolute differences divided by sum of absolute dense values, per group).
An empty group is blank. The temporary dense trajectory is removed after reporting.

Compare both videos and latent curves. If B recovers substantially more than C,
stale KV is the stronger suspect. If C recovers more, prioritize skipped outputs.
Effects may interact and need not add up. These are two single-seed diagnostics.
Do not interpret runtimes as production speedups.

Requires sibling experiments 4, 12, 26 and the same SGLang environment.
Run `python3 test_ablation.py` for a CPU hook and mask check.

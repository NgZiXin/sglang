# Experiment 30 — Dynamic full refresh from first-block KV change

Run `sbatch slurm/sem2/week0/experiment30/generate.sh` from the repository root.
One Street video, seed 42, H100. Keep experiments 4, 12 and 26 alongside this folder.

Experiment 26 first proposes a token mask using absolute historical CFG,
sigma distance, alpha 0.5 and lambda 0.023. Steps 1–4 and 49–50 remain dense.
There is no periodic refresh or age limit.

## Decision before sparse execution

For each position, z is the concatenation of the normalized first-block key
(before RoPE) and value. At the same position, RoPE preserves Euclidean distance.
The first self-attention precedes text cross-attention, so one projection
per position can serve both CFG branches in this Wan configuration.

- skipped_drift sums ||z(current) - z(last refresh)|| over proposed skips.
- step_drift sums ||z(current) - z(previous step)|| over all tokens.
- If skipped_drift > step_drift, refresh the whole step in both branches.
  Otherwise keep the proposed mask. The comparison is strict even at zero.

These are endpoint distances. No per-step magnitudes are accumulated.
The one-step reference is an experimental choice. It prevents an immediate
override after a dense step because the skipped set is a subset of all tokens.
A sharp jump in the current step can also increase the reference. A weak first
layer change may miss later layer errors. The probe adds first-block projections
and reductions without running a dense attention pass.

## Evaluation

In steps.csv compare proposed_fraction to fraction and inspect dynamic_full.
Drifts are zero placeholders when the proposal is already full or forced.
The proposal reflects this run's history, which changes after each override.
metrics.json lists dynamic_full_steps and the actual overall refresh fraction.
priority.npy records the original token scores. selected.npy records final masks.
The video and timings include the actual intervention. Compare steps 9–15,
video.mp4 and total denoising time against Experiment 26 Street alpha 0.5.
Any quality improvement may also reflect extra compute. A matched-compute
control would be needed to attribute gains specifically to refresh timing.

Run `python -B -m unittest -v test_drift` from here for CPU checks.

# Experiment 22 — frozen and dynamic velocity ranking

Run `sbatch generate.sh` for one dense and six sparse horse videos, seed 42.
All sparse cases use 46% average refresh, four warmup steps, two final full
steps and no maximum age. The single-step Wan budgets match Experiment 19.
Both CFG branches share each selection.

## Main comparison

dynamic_comparison.mp4 shows dense and raw_e (frozen) above dynamic_sigma
and dynamic_all. The three sparse cases share the raw e count at every step.

For each token let d be the L1 norm of the guided velocity difference divided
by the current guided velocity L1 norm (floor 1e-8). Use post-head predictions
before the scheduler. A measurement at step t first informs step t+1.

- raw_e freezes the average of the three consecutive d values from steps 1–4.
- dynamic_sigma updates only refreshed tokens. Compare the latest two fresh
  predictions, divide d by their sigma gap, then multiply this rate by the
  sigma distance since the latest refresh at selection time.
- dynamic_all ranks every token by the latest consecutive d, including
  approximate predictions from cached residuals. No sigma weighting.
  Both dynamic variants first rank using the step 3 to 4 change.

## Other frozen controls

comparison.mp4 retains dense / raw_e / raw_e_sigma above dense / poly_e /
poly_e0. raw_e_sigma multiplies the frozen score by the sigma distance since
last refresh. poly_e and poly_e0 vary the budget with frozen ranking.
This adapts HSA Appendix B to top-K selection with residual and KV caching.

## Measurements

Each sparse folder stores selected.npy (boolean) and priority.npy (float32)
in [50,21,30,52] order for step, latent time, row, column. Priorities are
pre-selection scores with zeros for full steps where ranking is unnecessary.
Frozen cases also save velocity_score.npy [21,30,52]. See summary.csv and
per-case steps.csv for timing, errors and counts.

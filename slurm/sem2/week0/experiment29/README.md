# Experiment 29 — Does stale self-attention KV suppress historical CFG?

Submit `sbatch slurm/sem2/week0/experiment29/generate.sh` from the repo root.
One Street video, seed 42. Keep experiments 4, 12 and 26 alongside this folder.
The live path is Experiment 26 with absolute historical CFG, alpha 0.5,
lambda 0.023, four warmup steps and two final dense steps.

At each sparse step, run three computations on the same live latent and timestep.

1. Live sparse attention uses cached KV for inactive tokens. Only this output
   drives the cache, token selection and denoising solver.
2. Dense attention provides current KV for all positions at each layer and
   the reference output on this same input. Its KV is discarded layer by layer.
3. A second sparse pass has the same active positions as the live pass.
   At every layer, inactive KV comes from the dense pass. Active queries,
   keys and values evolve within this second pass. Both sparse branches use
   the same previous live residual to measure historical CFG change.

Start with steps 9–15 in summary.csv. Values are means of step statistics.

- live_change and fresh_change are mean guided MAE against the same stale
  residual among refreshed tokens. A larger fresh_change supports suppression.
- active_dense_gap and fresh_dense_gap measure refreshed outputs against
  dense on the current input. A small fresh_dense_gap checks the intervention.
- live_priority and fresh_priority are per-step median scores. fraction is
  actual refresh. fresh_fraction applies the threshold to corrected rates
  updated only when the live policy refreshes, without singleton promotion.
- missed_fraction counts skipped tokens with live guided MAE above 0.10 versus
  dense. recovered_fraction counts the subset the corrected score would flag.
  Both fractions use all tokens as denominator.

The extra passes never drive a separate trajectory. The test isolates the
immediate KV effect conditional on live history. It cannot quantify cumulative
trajectory drift or prove that changing selection improves video quality.
Timing includes all diagnostic work and cannot measure cache speedup.

steps.csv gives individual steps. paired.npz contains [50,32760] token maps
in temporal, row, column order. Use selected.npy to filter change maps to
refreshed tokens. Step 1 has no previous residual. Full steps share the live
output across paths. Ignore priorities for forced steps.

Run `python -B -m unittest -v test_probe` here for the CPU check.

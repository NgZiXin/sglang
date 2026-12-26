# Experiment 13

Run `sbatch slurm/sem2/week0/experiment13/generate.sh` from the cluster checkout.
One job runs dense, A and B in that order, each once for "a horse galloping across an open field", seed 42.
Keep experiment4 available for its sparse Wan implementation.

A uses historical CFG fraction and the adjacent sigma drop. B adds mean pre-decision
token age. Both use the frozen coefficients in coefficients.json. Optional reproduction
with `python fit.py PATH_TO_EXPERIMENT12_SUITE` uses the five non-horse prompts,
both seeds, steps 3 through 48, and Experiment 12's standardized ridge fit.
The cluster generation job needs neither the suite nor a fitting step.

Each token score is its historical CFG MAE per unit sigma times the sigma
drop since its last refresh. The fraction above 0.1 feeds the regression.
Clip its prediction to [0,1], round to the nearest token count, then select
the highest scores. One token is promoted to two for Wan shape compatibility.
Steps 1, 2, 49 and 50 are dense. There is no age cutoff or threshold sweep.

Read comparison.mp4 left to right as dense, A, B. Use summary.csv for actual
active fractions, denoising speedups, latent and video differences. Check steps.csv
for realized counts, predicted ratios, inputs and timings. Forced steps leave
predictor fields blank. Compare quality alongside measured compute because the
two policies can select different counts. This is a single-seed smoke test.

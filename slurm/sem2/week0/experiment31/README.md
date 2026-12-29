# Experiment 31 — Residual-reconstructed KV

Run `sbatch slurm/sem2/week0/experiment31/generate.sh` from the checkout root.
One H100 job generates Street, seed 42. Keep experiments 4, 12 and 26 alongside
this directory. Compare with Experiment 26 Street alpha 0.5.

The same absolute historical CFG policy runs live (lambda 0.023, alpha 0.5,
sigma distance, dense steps 1–4 and 49–50). No dynamic full-refresh rule.
Selection can diverge from Experiment 26 as reconstructed attention changes
the outputs and historical scores.

Each branch stores the input to every block minus the current patch embedding
at the token's last refresh. Block 1 has zero residual. For skipped positions,
add the saved residual to today's patch embedding, apply that block's current
normalization and timestep modulation, project K and V, normalize K and apply
RoPE at the original position. Merge with the active K and V before attention.
Only refreshed tokens update stored residuals. With no active queries, the whole
block stack is skipped. The final output uses Experiment 26's residual merge.

Each sparse step with active queries now projects KV for every position.
Only active positions run query projection, attention queries, cross-attention
and FFNs. Do not infer runtime from the token fraction alone. The intermediate
residuals are approximate, especially in deeper layers.

Inspect video.mp4, metrics.json, steps.csv, selected.npy, priority.npy and
refresh.svg under the Experiment 31 scratch directory. Check steps 9–15 and
total denoising time against Experiment 26. The reconstructed_token_layers
counter includes both guidance branches.

Run `python -B -m unittest -v test_reconstruct` here for a CPU model check.
It substitutes a position-dependent operation for the CUDA rotary kernel.

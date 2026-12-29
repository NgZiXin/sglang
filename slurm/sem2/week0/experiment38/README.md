# Experiment 38 — Does low historical KV change predict safe reuse?

Submit one job from the repository root with
`sbatch slurm/sem2/week0/experiment38/generate.sh`.
Requires experiment12/prompts.tsv. One dense Horse video, seed 42,
Wan 2.1 T2V 1.3B, CFG 6, shift 8, 50 steps, one H100 96 GB.
Extra attention probes make runtime unsuitable for measuring acceleration.

## Read report.html first

The two error tables answer different questions. Lower attention error means
other queries were less affected by stale KV. Lower guided output error means
the chosen tokens themselves tolerate reuse of the previous stack residual.
A useful policy should improve on historical CFG at comparable cost. The
green cells show improvements within each table. Top layers are exploratory
choices on this video and need independent confirmation.

- Reference steps 15, 20, 25. Measure change over the previous 1 or 4 steps,
  then keep those rankings fixed for target gaps 1, 2, 4, 6, 8 and 10.
- k_01 through k_30 and v_01 through v_30 use each layer's post-RoPE K or V.
  Each score is the L1 norm of the vector difference divided by the L1 norm
  of the older vector, averaged over conditional and unconditional branches.
  k_mean and v_mean average these scores over layers. No learned weights.
- history_cfg measures the guided output MAE from reusing a historical
  residual with the reference step's current input and head. Every token has
  the same history length so sigma normalization would leave its rank unchanged.
- Pick the lowest 8,190 scores per policy. Random is a seeded control.
  Exclude the 512 evaluation queries from selection. Reuse one selected set
  for every layer and branch, just as in a whole-stack token cache.
- For each target and each layer, replace only those K and V entries with
  their reference-step versions. Compare SDPA against fresh SDPA on the
  same sampled queries. Check fresh SDPA against native dense attention.
  Changes never propagate downstream or affect generation.
- Results cover the target step only. No live history feedback, accumulated
  error or timing benefit is measured. A uniform 25% replacement isolates
  ranking quality and is not a proposed deployment budget.

## Files

- summary.csv averages each policy, history length and gap over three
  reference steps. attention_rel is the average relative L1 attention error
  over 30 layers and two branches. future_cfg is mean absolute guided reuse
  error on selected tokens. safe_fraction uses the experimental 0.10 cutoff.
  future_k and future_v average the actual future relative changes across layers.
- correlations.csv gives these token metrics by reference step plus Spearman
  rho over all tokens against future CFG, layer-mean K and V changes, and
  same-layer change for individual layer signals. Positive rho means larger
  past changes tend to predict larger future changes.
- layers.csv has 138,240 isolated tests with query layer, branch and fresh_check.
- past_ANCHOR_HISTORY.npz and future_ANCHOR_GAP.npz store scalar changes
  k and v [30,32760], cfg [32760]. Reshape a token vector to [21,30,52].
  The past files also include the held-out query indices. Raw KV is discarded.

Run `python -B -m unittest -v test_probe` here for the synthetic CPU checks.

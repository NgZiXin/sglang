# Experiment 39 — How much KV change is due to timestep conditioning?

Run `sbatch slurm/sem2/week0/experiment39/generate.sh` from the repository root.
One Horse video on one H100 96 GB. Uses experiment12/prompts.tsv and the
Experiment 38 dense settings (seed 42, 50 steps, guidance 6, shift 8).
The extra passes are diagnostic. Their outputs never feed the scheduler.
Do not interpret the run time as a caching speedup.

## Read report.html first

1. Compare local and stack time updates. A larger improvement when updating
   time from block 1 suggests that earlier layers carry important time effects.
2. Check attention_rel for shift_16 through shift_512 against stale. A smaller
   error indicates that the sample-based correction helps on held-out queries.
3. Inspect the four-step layer charts and per-layer CSVs before drawing
   conclusions from averages. There is one prompt and one seed.

## Design

For each reference step (15, 20, 25) and gap (1, 2, 4, 6, 8, 10) measure both
CFG branches independently across 30 layers. K is measured after norm and RoPE.

| State | Input | Time |
|---|---|---|
| A | old | old |
| B | old | current |
| C | current | old |
| D | current | current |

Local uses each block's dense input and changes just its attention modulation.
Stack starts from the patch embeddings and runs the two mixed conditions B,C
through every block with changed timestep conditioning, holding the text and
positions fixed. Patch embedding is independent of time. A is reprojected from
the saved old hidden state and D is captured from the native current pass.
These mismatched latent/time pairs isolate model responses at fixed inputs.
They are not separate physically consistent denoising trajectories.

effects.csv contains 4,320 rows. Drift, time_only, input_only, interaction,
after_time and after_input are L1 magnitudes of D-A, B-A, C-A, D-B-C+A, D-B
and D-C divided by the L1 magnitude of A. attribution.csv summarizes them.
time_reduction is one minus mean after_time divided by mean drift.
It measures error removed, not a unique causal percentage.

For signed attribution split the interaction equally. Project the mean time
effect ((B-A)+(D-C))/2 onto D-A and divide the dot product by squared drift.
This time_share plus the corresponding input share equals one for nonzero
drift. Components may oppose each other. shared_energy measures the fraction
of squared drift explained by a single mean shift across every token.
It does not establish that the shared component comes from time.

layers.csv contains 10,800 rows and summary.csv aggregates by policy and gap.
A fixed random 8,190 KV positions are replaced. Current queries are always
fresh. Compare pre-projection attention on 512 separate held-out positions
against fresh sampled SDPA, checked against the native dense result. Relative
KV errors here use the fresh magnitude on replaced positions, unlike effects.csv.
Corrections use nested subsets of 16, 64, 256 or 512 other fresh positions
to estimate a mean change vector per branch, layer and feature. shift_oracle
uses all tokens including the targets as a descriptive reference. A uniform
shift on only some keys need not preserve softmax. Each test is layer-local
and no corrected attention is fed into the following layer.

Run `python -B -m unittest -v test_probe` here for synthetic CPU checks.
The test substitutes an identity rotation for the GPU rotary kernel.

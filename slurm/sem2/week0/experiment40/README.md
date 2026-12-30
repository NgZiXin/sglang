# Experiment 40 — Can skipped tokens advance through Wan blocks cheaply?

From the checkout root run `sbatch slurm/sem2/week0/experiment40/generate.sh`.
Needs experiment12/prompts.tsv. One H100 96 GB job runs dense Horse seed 42,
50 denoising steps, CFG 6, shift 8. It keeps the same three anchors (15, 20,
25), six gaps (1, 2, 4, 6, 8, 10), 8,190 skipped positions and 512 disjoint
fresh queries as Experiment 39. Only the dense generation feeds the solver.

## How to interpret report.html

1. Compare sa_gated with sa_regated and ffn_gated with ffn_regated.
   Regated holds the gate at its current value on both outputs. A lower
   ratio suggests updating that gate helps locally. Compare absolute change
   (mae in drift_summary.csv) too, since the normalizers differ.
2. Compare current_gates against old_gates, then refresh_cross, refresh_ffn
   and refresh_both. Lower terminal_rel means a closer hidden state before
   the output head. Lower attention_rel means less disturbance to other tokens.
3. Compare the controlled tests with stale_kv and cumulative. These are
   single-interval experiments, not end-to-end acceleration measurements.

## Dense drift

components.csv includes 10,800 rows across both branches. The block output
is hidden, cumulative is that output minus the step's patch embedding, and
block is output minus block input. Raw self-attention is after output projection.
FFN raw is before its residual gate. Cross-attention has unit residual gate.
Relative L1 divides mean absolute change by mean absolute reference magnitude.
Median, p90 and below_10 are computed across individual token ratios within
each layer. The summary averages these layer statistics. block_share projects
each gated component's change onto the change in the block update. Large
positive and negative shares can cancel. Rounding in native additions can
keep the sum from exactly matching one. This is descriptive, not causality.

Each drift_ANCHOR_TARGET_BRANCH.npz contains mean and worst relative changes
over layers for each component and token (reshape each row to 21 x 30 x 52).
These files omit the large hidden vectors. Both masks are stored as indices.

## Replay on skipped positions

Each policy applies one mask across all layers and both CFG branches. Fresh
queries and non-skipped KV always come from the original pass. Skipped paths
advance through the block stack, while their effect on fresh attention is
measured separately at each layer and never propagated into active tokens.

- stale_kv reconstructs old KV using the old block input and old time.
- cached_hidden uses the same old input with current modulation.
- cumulative adds the cached cumulative residual to the current patch input.
- old_gates and current_gates replay the three cached raw sublayer outputs
  from the current patch input with either old or current residual gates.
- refresh_cross and refresh_ffn recompute the named operation on the replayed
  state using current gates. refresh_both recomputes both operations.
- oracle_sa supplies the measured dense current self-attention result,
  retaining cached cross-attention and FFN outputs with current gates.
  This requires information unavailable for a fully skipped token.

layers.csv has 9,720 rows. Errors use fresh target magnitudes. summary.csv
aggregates across branches, anchors and layers, except terminal_rel which
uses block 30. The fresh check compares sampled SDPA against native attention.
The first comparison also verifies subset KV projection at original positions.

Run `python -B -m unittest -v test_probe` in this directory to simulate a full
50-step trajectory on a small CPU model. Its position transform is an identity.

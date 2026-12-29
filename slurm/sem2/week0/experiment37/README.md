# Experiment 37 — Can V norm identify safe KV reuse?

Run `sbatch slurm/sem2/week0/experiment37/generate.sh` from the SGLang root.
Requires experiment12/prompts.tsv. One dense Wan 2.1 1.3B Horse video on
one H100 96 GB, seed 42, shift 8, CFG 6, 50 steps. All probes are read-only.
The extra work makes timings unsuitable for benchmarking generation speed.

## Read report.html first

Compare large_old_v to small_old_v, random and history_cfg at the same gap.
Lower attention_rel is better. Check source_cfg too. A policy can preserve
other tokens' attention but still choose tokens with high local reuse error.
If old_v_vs_influence is negative, smaller cached V norms tend to receive
more attention now. That alone does not establish lower attention error.

All policy names describe which KV entries are replaced with old entries.
Every intervention replaces 8,190 of 32,760 tokens and measures the same
512 uniformly sampled queries held out of all selections. The reference and
perturbed outputs use PyTorch SDPA on the sampled queries against all keys.
fresh_check compares sampled fresh attention with the native dense output.
The run fails if this relative L1 difference exceeds 2% on any layer.

- random uses a reproducible subset per anchor and target.
- history_cfg caches the lowest absolute guided residual-reuse errors from
  anchor minus one to anchor using the current head at the anchor. This
  history has a common interval for all tokens, so sigma scaling would not
  change the ranking. It does not model a live asynchronous cache.
- small_old_v and large_old_v use the L2 norm of V across all heads at the
  anchor, ranked separately per layer and branch. DuCa suggests caching large V.
- large_old_layer15 and large_old_consensus use shared masks across both
  guidance branches and all layers. They average ranks across the two branches
  at layer 15 or across all 30 layers and both branches.
- large_current_v and low_current_influence are diagnostic references using
  current dense information. Influence is the mean probability received by
  a key from sampled queries and heads, computed in chunks. It is evaluated
  on the same queries and is an optimistic diagnostic, not a deployable score.

## Measurements

Anchors 15, 20, 25 and gaps 1, 2, 4, 6, 8, 10. Each layer is tested independently
using fresh inputs. Attention error is measured before output projection.
Differences never propagate into later layers or the solver. The experiment
cannot directly establish video quality or speed at a given skip ratio.

- layers.csv gives 8,640 interventions. summary.csv averages each policy and
  gap over 3 anchors, 30 layers and 2 branches. incoming_mass is the fraction
  of sampled attention assigned to replaced entries. source_cfg uses the
  actual anchor-to-target guided error on those entries.
- correlations.csv gives 1,080 Spearman measurements, including old vs
  current V rankings. rank_summary.csv averages by gap and layer.
- layer_ranks.csv gives the 30 by 30 correlation matrix of branch-averaged
  V ranks at step 20. Rows and columns follow layer order.
- maps_layer{1,15,30}.npz stores scalar token maps for steps 20 to 24,
  conditional branch, plus held-out indices. Reshape maps to (21,30,52).
  report.html displays slice 11. No full KV or attention matrices are saved.

Run `python -B -m unittest -v test_probe` inside this directory for CPU tests.

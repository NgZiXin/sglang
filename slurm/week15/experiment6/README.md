# CHAI full-context partial attention: harp to piano

This experiment copies experiment 5 and uses Wan2.1-T2V-1.3B for the fixed pair
`A person is playing harp` -> `A person is playing piano`.
Source A and target B share the seed, 50-step noise grid,
flow shift, resolution, CFG scale, and negative prompt. The implementation lives
entirely in this folder; hooks are installed on one eager GPUWorker and removed
on exit. Existing experiments and SGLang runtime files are unchanged.

## Run

From the repository on the cluster:

```bash
sbatch slurm/week15/experiment6/wan_chai_hsa.sh
# Optional: also generate a dense 50-step target with the same CHAI injections.
sbatch slurm/week15/experiment6/wan_chai_hsa.sh --dense-control
# Validate/inspect the configuration without a GPU or model load.
python slurm/week15/experiment6/wan_chai_hsa.py --dry-run --output-dir /tmp/chai-hsa-plan
```

The launcher follows `slurm/chai_baseline` and uses `slurm/common.sh` and its
cluster environment. It requests one H100 96GB. It runs one prompt pair, without
VBench batch evaluation. Extra arguments override defaults, for example
`--piano-fractions 0.8 0.6 0.4`. The optional `--piano-fraction 0.4` overrides all
three phases with a uniform fraction.

## Schedule (one-based model evaluations)

| Target evaluations | Complete fresh transformer computation |
| --- | --- |
| 1, 2, 6, 11, 16 | All video tokens |
| 3-5, 7-10, 12-15 | Piano-mask tokens only |
| 17-50 | All video tokens |

Only at full evaluations 2, 6, 11, and 16, first-block queries use source A's
post-QK-norm, post-RoPE K and projected V at the same sigma and CFG branch.
Only those four source evaluations are cached (eight captures across both CFG
branches). Since A and B have identical schedules, source and target evaluation
indices match exactly. This is replacement, not concatenation.

During partial evaluations, only the selected tokens enter each block's QKV
projections, self-attention queries, cross-attention, and feed-forward network.
Their queries retain the original 3D RoPE positions. In every block, including
block 1, partial self-attention uses freshly projected active-token queries
against the complete N-token TARGET K/V bank: active entries are refreshed at
the current step, and inactive entries remain cached from the most recent full
target evaluation. With M active tokens, these calls attend M queries against
N keys. No source K/V is injected during partial steps. Normal text
cross-attention remains enabled for active tokens.

The first-layer target cache is captured BEFORE replacing K/V with source K/V
at a full step. For example, partial step 3 combines fresh piano K/V from target
step 3 with inactive target K/V captured at step 2, including in block 1; it
does not indirectly reuse source step-2 K/V. Deeper blocks use the same target
cache/update mechanism. A full-target bank is retained per layer and CFG branch.
Both CFG branches use the same video-token mask. Inactive queries are not
recomputed on partial steps. No deep-block residual caching is used. The stock
patch embedding and final output head remain full-grid linear operations;
inactive output predictions are discarded by the regional sampler.

## Piano mask

The actual T5 token positions for `piano` are resolved from the loaded tokenizer.
At full target steps 2, 6, and 11, normalized positive-branch cross-attention
Q/K are used to compute P(piano | video patch), including the complete text
softmax denominator. Scores are averaged across one-based layers
5/10/15/20/25/30 and every second head. Scoring is query-chunked to avoid storing
the entire video-to-text attention matrix.

Each latent frame selects spatial tokens according to the phase:

| Mask refreshed at | Partial evaluations using the mask | Top fraction | Tokens at the default size |
| --- | --- | --- | --- |
| 2 | 3-5 | 75% | 24,570 / 32,760 |
| 6 | 7-10 | 50% | 16,380 / 32,760 |
| 11 | 12-15 | 25% | 8,190 / 32,760 |

Both spatial and temporal dilation radii default to zero, so each selected
token remains one token without adding neighboring patches or frames.
These are configurable experimental defaults, not a validated piano segmentation
policy. The mask is frozen until the next full refresh. Setting either radius
above zero explicitly enables dilation and can increase coverage substantially;
the audit records the resulting coverage.

## Regional UniPC

The experiment uses the repository's FlowUniPCMultistepScheduler formulas.
The fine solver advances active piano coordinates at every global evaluation.
The coarse solver commits predictions only at genuine full evaluations
1/2/6/11/16/.../50. Its sigma array is an exact subset of the original shifted
grid; it is not shifted a second time.

As in experiment 5, this copy does not construct intermediate inactive states
at noise levels 3, 4, and 5. Partial forwards consume active piano latents,
fresh active K/V and cached inactive target K/V, along with text conditioning.
Wan's patch embedding uses non-overlapping patches, so inactive input patches
cannot change the active patch embeddings.

After the full evaluation at 2, inactive coordinates stay at the corrected
step-2 anchor during the partial forwards at 3, 4, and 5. After evaluating step 5,
UniP predicts the inactive coordinates directly from that anchor/history to the
step-6 noise level, assembling the full input for evaluation 6. The same rule
applies to 6->11 and 11->16. No intermediate prediction is added to the coarse
history. The per-step audit records `held_at_full_anchor` versus
`advanced_to_coarse_endpoint` and whether an endpoint predictor was called.

At a full evaluation, each region uses the corrector associated with its inbound
fine or coarse trajectory. The resulting combined corrected latent becomes
the common coarse anchor. If a refreshed mask activates previously inactive
coordinates, the fine history restarts from that full evaluation's fresh
prediction (order-1 startup) rather than pretending those coordinates had fine
predictions at skipped steps. Mask contraction preserves valid fine history.
This also handles the transition to all-active computation at step 16.

This is a proposed multirate adaptation of UniPC with full-context cached target
attention, not vanilla HSA's cached Euler update. Inactive target K/V can be
stale between full evaluations. GPU generation and mask quality must be checked
on the cluster; CPU tests validate the formulas, state isolation, hooks, and
cache/schedule invariants.

## Outputs

- `a_full.mp4`, `b_chai_hsa.mp4` and optional `b_chai_dense.mp4`.
- `experiment.json`: exact settings, text-token positions, and schedule.
- `masks/step_02.npz`, `step_06.npz`, `step_11.npz`: float attention scores and
  boolean masks in [latent frame, token height, token width] order.
- Per-run `*_audit.json`: branch/layer calls, full-step source injections,
  partial query/full-key lengths, target cache origin and anchor steps, mask
  coverage, regional solver commits/restarts, cache sizes,
  and actual transformer token work relative to dense execution.
- Per-run performance JSON, `summary.csv`, and `experiment.log`.

The dense control uses the same 50-step UniPC schedule and source injection at
steps 2/6/11/16. Its comparison with the hybrid includes both sparse execution and
the regional solver adaptation. Token-work fractions exclude mask-probe,
scheduler, patch embedding, output-head, and cache-management overhead; use
measured denoising times for speed claims.

## CPU regression tests

```bash
python -m pytest slurm/week15/experiment6/test_chai_hsa.py -q
```

The tests load the repository scheduler source directly, avoiding GPU runtime
initialization. They require PyTorch, SciPy, Diffusers, NumPy, and pytest.

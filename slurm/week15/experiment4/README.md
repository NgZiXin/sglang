# CHAI + heterogeneous denoising: bicycle and car

This experiment uses Wan2.1-T2V-1.3B for the fixed pair `a bicycle` ->
`a bicycle and a car`. Source A and target B share the seed, 50-step noise grid,
flow shift, resolution, CFG scale, and negative prompt. The implementation lives
entirely in this folder; hooks are installed on one eager GPUWorker and removed
on exit. Existing experiments and SGLang runtime files are unchanged.

## Run

From the repository on the cluster:

```bash
sbatch slurm/week15/experiment4/wan_chai_hsa.sh
# Optional: also generate a dense 50-step target with the same CHAI injections.
sbatch slurm/week15/experiment4/wan_chai_hsa.sh --dense-control
# Validate/inspect the configuration without a GPU or model load.
python slurm/week15/experiment4/wan_chai_hsa.py --dry-run --output-dir /tmp/chai-hsa-plan
```

The launcher follows `slurm/chai_baseline` and uses `slurm/common.sh` and its
cluster environment. It requests one H100 96GB. It runs one prompt pair, without
VBench batch evaluation. Extra arguments override defaults, for example
`--car-fractions 0.8 0.6 0.4`. The optional `--car-fraction 0.4` overrides all
three phases with a uniform fraction.

## Schedule (one-based model evaluations)

| Target evaluations | Complete fresh transformer computation |
| --- | --- |
| 1, 2, 6, 11, 16 | All video tokens |
| 3-5, 7-10, 12-15 | Car-mask tokens only |
| 17-50 | All video tokens |

At evaluations 2-16 inclusive, first-block queries use source A's post-QK-norm,
post-RoPE K and projected V at the same sigma and CFG branch. Since A and B
have identical schedules, source and target evaluation indices match exactly.
This is replacement, not concatenation. There is no source injection at step 1
or after step 16.

During partial evaluations, only the selected tokens enter each block's QKV
projections, self-attention queries, cross-attention, and feed-forward network.
Their queries retain the original 3D RoPE positions. In blocks 2 onward, active
K/V entries are fresh; inactive entries remain those from the last completed
full target evaluation: 2 for steps 3-5, 6 for 7-10, and 11 for 12-15. Both CFG
branches have separate caches but use the same video-token mask. Bicycle
queries are not recomputed on partial steps. No deep-block residual caching is
used. The stock patch embedding and final output head remain full-grid linear
operations; inactive output predictions are discarded by the regional sampler.

## Car mask

The actual T5 token positions for `car` are resolved from the loaded tokenizer.
At full target steps 2, 6, and 11, normalized positive-branch cross-attention
Q/K are used to compute P(car | video patch), including the complete text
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
These are configurable experimental defaults, not a validated car segmentation
policy. The mask is frozen until the next full refresh. Setting either radius
above zero explicitly enables dilation and can increase coverage substantially;
the audit records the resulting coverage.

## Regional UniPC

The experiment uses the repository's FlowUniPCMultistepScheduler formulas.
The fine solver advances active car coordinates at every global evaluation.
The coarse solver commits predictions only at genuine full evaluations
1/2/6/11/16/.../50. Its sigma array is an exact subset of the original shifted
grid; it is not shifted a second time.

After a full evaluation at 2, intermediate bicycle states at 3, 4, and 5 are
read-only evaluations of the UniP predictor from the corrected step-2 anchor
and its committed prediction history, with the destination sigma changed.
They do not call the model, advance the coarse step index, or append synthetic
predictions. The same rule applies to intervals 6->11 and 11->16.

At a full evaluation, each region uses the corrector associated with its inbound
fine or coarse trajectory. The resulting combined corrected latent becomes
the common coarse anchor. If a refreshed mask activates previously inactive
coordinates, the fine history restarts from that full evaluation's fresh
prediction (order-1 startup) rather than pretending those coordinates had fine
predictions at skipped steps. Mask contraction preserves valid fine history.
This also handles the transition to all-active computation at step 16.

This is a proposed multirate adaptation of UniPC, not vanilla HSA's cached Euler
update or a proven equivalent of a dense run. Attention context for skipped
regions is intentionally stale. GPU generation and mask quality must be checked
on the cluster; CPU tests validate the formulas, state isolation, hooks, and
cache/schedule invariants.

## Outputs

- `a_full.mp4`, `b_chai_hsa.mp4` and optional `b_chai_dense.mp4`.
- `experiment.json`: exact settings, text-token positions, and schedule.
- `masks/step_02.npz`, `step_06.npz`, `step_11.npz`: float attention scores and
  boolean masks in [latent frame, token height, token width] order.
- Per-run `*_audit.json`: branch/layer calls, source injections, inactive K/V
  anchor steps, mask coverage, regional solver commits/restarts, cache sizes,
  and actual transformer token work relative to dense execution.
- Per-run performance JSON, `summary.csv`, and `experiment.log`.

The dense control uses the same 50-step UniPC schedule and source injection at
steps 2-16. Its comparison with the hybrid includes both sparse execution and
the regional solver adaptation. Token-work fractions exclude mask-probe,
scheduler, patch embedding, output-head, and cache-management overhead; use
measured denoising times for speed claims.

## CPU regression tests

```bash
python -m pytest slurm/week15/experiment4/test_chai_hsa.py -q
```

The tests load the repository scheduler source directly, avoiding GPU runtime
initialization. They require PyTorch, SciPy, Diffusers, NumPy, and pytest.

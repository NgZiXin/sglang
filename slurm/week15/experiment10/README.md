# Dense Q drift for new and reuse regions

This is a diagnostic experiment based on experiment8, with the fixed default
pair `a bicycle` -> `a bicycle and a car`. Both generations use the same seed,
50-step noise schedule, resolution, CFG settings and negative prompt.

The target uses source K/V in block 1 at steps **2-16 inclusive** (15 model
evaluations), separately for each CFG branch. Every block computes every video
token at every step, using the stock dense scheduler. There is no partial
execution, held latent, adaptive refresh or DBCache activation.

## Run

From the repository on the cluster:

```bash
sbatch slurm/week15/experiment10/wan_q_drift.sh

# Change the prompt pair and the phrase used for the new-region mask together.
sbatch slurm/week15/experiment10/wan_q_drift.sh \
  --prompt-a 'a person holding a burger' \
  --prompt-b 'a person eating a burger' --mask-entity eating

# No GPU, model load, NumPy or PyTorch needed for the plan.
python slurm/week15/experiment10/wan_q_drift.py --dry-run --output-dir /tmp/q-drift
```

`--fn 4` names the main probe depth, not the amount of actual computation.
The default probes are blocks 1, 2 and 4; Fn is always included. To collect
only block 4, pass `--probe-layers 4`. Blocks are one-based.

## What is measured

At step 2, the positive branch's cross-attention to the tokenized `car` phrase
is averaged across layers 5/10/15/20/25/30 and every second head, with the full
text softmax denominator. Per latent frame, the smallest highest-score patch
set retaining at least 90% of the entity attention mass defines the **new**
region. Its complement is the **reuse** region. This is an attention mask,
not verified object segmentation. There is no dilation. The same mask stays
frozen for all subsequent steps, probe layers and both CFG branches.

Self-attention Q is captured after QK normalization and RoPE, before attention.
For each region, layer and branch, steps **2-18** are compared with:

- `previous`: fresh target Q from the immediately preceding step; step 2
  therefore compares against step 1 using the step-2 mask.
- `anchor`: fresh target Q from the fixed mask/anchor step 2. The anchor rows
  at step 2 are zero by definition. This is a fixed reference, not an adaptive
  or simulated last-refresh policy.

Metrics are `mean_l1`, `mean_abs_reference`, `relative_l1`, and
`p95_token_relative_l1`. Relative L1 is the region mean absolute difference
divided by the region mean absolute reference Q, clamped below at `1e-8`.
P95 uses each token's own relative L1 over heads/channels. Empty regions have
zero tokens and blank metric cells, rather than misleading zero drift.
The CSV includes current/reference sigmas and their absolute gap.

To start, filter `q_drift.csv` to `layer=4`, `branch=positive`, and compare
`new` with `reuse` for each reference type. Check the negative branch too.
Q drift is a candidate signal; this experiment does not measure the error
from replacing fresh computation with a cache.

## Outputs and cost

- `q_drift.csv`: 408 data rows with the defaults (17 steps x 3 blocks x
  2 branches x 2 references x 2 regions), flushed after each measured step.
- `frozen_mask.npz`: raw scores, normalized spatial attention, and boolean
  mask in `[latent frame, token height, token width]` order.
- `a_full.mp4`, `b_chai_dense.mp4`: complete 50-step source and target videos.
- `experiment.json`, `*_audit.json`, `*_perf.json`, `experiment.log`.

`--mask-step` and `--probe-end-step` change the fixed anchor and diagnostic
window. They do not change the 50-step generation or source injection schedule.
`--attention-mass` changes mask coverage, not a fixed percentage of tokens.

Q snapshots use CPU float32, retaining only the previous step, fixed anchor,
and current step. At the default size, each block/branch snapshot is about
192 MiB; collection can temporarily retain about 3.4 GiB for three blocks and
two branches. Snapshots are released after step 18. Source K/V stays on GPU,
as in experiment8. CPU copies and diagnostic reductions add substantial
overhead, so these timings are not acceleration benchmarks.

The runtime imports experiment8's unmodified `chai_hsa_runtime.py` for its
injection hooks, matching-schedule checks and attention-mask functions. Keep
experiment8 beside experiment10 in the checkout. Only one eager GPU worker
and the Wan2.1 T2V architecture are supported.

## CPU checks

```bash
python -m unittest discover -s slurm/week15/experiment10 -p 'test_*.py' -v
```

The arithmetic/CLI tests require NumPy but do not initialize SGLang or CUDA.

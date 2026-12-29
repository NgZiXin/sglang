# Experiment 32 — Self-attention-only caching

Run `sbatch slurm/sem2/week0/experiment32/generate.sh` from the checkout root.
This runs one Street video, seed 42, on an H100. Keep experiments 4, 12
and 26 in the checkout.

Compare with Experiments 26 and 31. Absolute historical CFG with sigma distance
selects query positions at each step using lambda 0.023 and alpha 0.5.
All positions refresh on steps 1–4 and 49–50. There is no periodic, age or
KV drift override. Token choices can diverge as the generated trajectory changes.

## What is reused

Each layer and guidance branch saves its self-attention result after output
projection and before the residual gate. Only active positions execute Q
projection, self-attention queries and output projection. The Q buffer is padded
for Wan's existing joint rotary kernel, then gathered before attention.
All positions supply K and V from the current layer input. They apply the current
gate, cross-attention and FFN, then propagate their resulting hidden states.
Later layers can still inherit errors from earlier cached attention outputs.

Historical CFG still compares refreshed tokens to a hypothetical reuse of the
previous whole-stack residual. This preserves the prior scheduling signal as
a proxy. It does not measure the exact error of skipping self-attention alone.
The stale whole-stack residual only enters the estimator. The scheduler always
receives the output of the current full token stream.

## Evaluation

The output folder under $SCRATCH/sglang/outputs/sem2/week0/experiment32
contains video.mp4, steps.csv, refresh.svg, metrics.json, selected.npy,
priority.npy and perf.json. The active fraction measures self-attention query
coverage. Use measured denoising duration for the runtime comparison.
Inspect steps 9–15, compare against the dense Street reference and check
whether better agreement justifies the cost of dense cross-attention and FFN.
No other video generation is required for these existing baselines.

Run `python -B -m unittest -v test_sa` in this folder. A CPU model checks the
sparse path against dense attention followed by output replacement on a fixed
mask sequence, including steps with no active queries and both CFG branches.
The GPU script separately checks executed query counts against the live masks.

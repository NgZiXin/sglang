# Experiment 31 — Cached block outputs versus residual reconstruction

Run `sbatch slurm/sem2/week0/experiment31/generate.sh` from the checkout root.
One H100 job generates Street, seed 42. Keep experiments 4, 12 and 26 alongside
this directory. Each run uses its own output folder.

| Optional argument | Inputs used for skipped KV in blocks 2–30 | Skipped final block output |
|---|---|---|
| block_output (default) | Previous block's cached output | Cached directly |
| kv_only | Previous block's cached output | Current patch embedding plus cached residual |
| residual (original) | Current patch embedding plus cached input residual | Current patch embedding plus cached residual |

The default adapts the block-output caching and sparse query pattern in
[Astraea section 3.2](https://arxiv.org/html/2506.05096v1). It retains our
historical CFG policy and one shared active set across layers. Astraea's LSE
score, skip penalty, budget search and custom kernels are outside this test.

All variants use the current patch embedding at block 1. For steps with active
queries, every layer projects K and V at all positions with current modulation
and RoPE. Only active positions run Q, attention queries, cross-attention and
FFN. For skipped tokens the input of block i is fetched at block i rather
than materializing a full sequence between every block. Only active entries
are updated. An empty query set bypasses the stack.

Historical CFG compares a fresh output against the corresponding reuse path
using today's output head. The score can change with the cache policy, so
masks may diverge. All modes use sigma distance, lambda 0.023, alpha 0.5,
dense steps 1–4 and 49–50, and no age or periodic override.

Compare video.mp4 against dense and check denoising time, active_fraction,
peak_allocated_gib and steps.csv against the original residual run.
Use `sbatch slurm/sem2/week0/experiment31/generate.sh kv_only` to isolate
intermediate KV changes. Append `residual` instead to rerun the original.

Run `python -B -m unittest -v test_reconstruct` here for CPU checks of all
three policies with a position-dependent substitute for CUDA RoPE.

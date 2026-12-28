# Experiment 23 — e + polynomial ranking comparison

Submit `sbatch generate.sh` here. One job runs three prompts from prompts.tsv,
each with seed 42, a fresh dense baseline, historical CFG and dynamic sigma.
Nine generations in total. Both sparse cases use Experiment 19's single-step
e polynomial with alpha 7.7130644688, four warmup steps, two final full steps,
46% average recomputation and no age cap. The schedule itself also saturates
at 100% on steps 5, 47 and 48. Wan 2.1 T2V 1.3B, 50 steps, guidance 6, shift 8.

Both rankings multiply the last measured rate by elapsed sigma distance.
Historical CFG measures the stale residual's guided output MAE at the current
input. Dynamic sigma uses relative L1 change in guided velocity between a
token's two latest fresh evaluations, normalized by the current magnitude.
Each rate divides its measurement by the sigma interval between refreshes.

The root summary.csv contains all nine runs. Each prompt has a comparison.mp4
(dense, historical CFG, dynamic sigma), summary.csv and per-case video.mp4,
metrics.json, steps.csv and logs. Sparse cases save selected.npy and priority.npy
[step, latent time, row, column]. Full refresh steps have zero priority maps.
The sparse implementation imports TokenCache from experiment4.

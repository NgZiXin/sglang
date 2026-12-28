# Experiment 28 — Relative historical CFG

From the repository root run `sbatch slurm/sem2/week0/experiment28/sweep.sh`.
One H100 job generates six cached videos sequentially for horse, harp and
street, each with alpha 0.5 and 1. To run just one use `sbatch slurm/sem2/week0/experiment28/generate.sh harp 1`.
Keep experiments 4 and 12 alongside this directory for the cache engine and prompts.

The settings match Experiment 26 apart from the signal and thresholds. Wan 2.1 T2V 1.3B uses seed 42,
guidance 6, shift 8 and 50 steps for 81 frames at 480 × 832 and 16 fps.
Steps 1–4 and 49–50 refresh all tokens. No age limit or fixed token budget applies.
The shared engine promotes a second token if only one is selected.

At a refresh, combine signed conditional and unconditional output differences
using CFG. Divide their channel MAE by the sigma interval and by the fresh
guided output's mean absolute magnitude plus 1e-8, separately per token.
Skipped tokens keep their previous rates. Refresh when the rate times the
sigma distance since the last refresh exceeds lambda / e_poly[t]**alpha.
Use lambda 0.02225 for alpha 0.5 and 0.0046661 for alpha 1.
Both settings average 50.22% refresh across the same three seed-42 dense
replays, including forced steps. Individual prompt rates can differ.
Compare against Experiment 26 at the same exponent and the existing dense videos.
Actual sparse refresh rates can differ from dense replay.

The sweep writes summary.csv and one folder per prompt and exponent (e.g. horse/alpha_1/) under
`$SCRATCH/sglang/outputs/sem2/week0/experiment28/sweep_<job>_<suffix>/`.
Each includes video.mp4, metrics.json, steps.csv, refresh.svg, priority.npy
and selected.npy. Forced steps have zero placeholder priorities.

Run `python -B -m unittest -v test_time` from this directory. Set NPZ_27 to
the Experiment 27 results directory for the optional Harp and Street replay.

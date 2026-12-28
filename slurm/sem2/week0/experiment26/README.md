# Experiment 26 — Historical CFG with a square-root threshold

Submit one cached video from the checkout root with
`sbatch slurm/sem2/week0/experiment26/generate.sh`. The default is horse.
Append `street` or `harp` to run one of those instead. The prompts match
Experiment 12, including "a person playing a harp". Seed 42, guidance 6,
Wan 2.1 T2V 1.3B, 81 frames at 480 × 832, 16 fps, 50 steps, shift 8.
Keep sibling experiments 4 and 12 in the checkout.

Steps 1–4 and 49–50 run densely. For every other step t, refresh token i
when its historical CFG error rate times the sigma distance since its last
refresh exceeds 0.023 / sqrt(e_poly[t]). The saved Wan e + polynomial column
comes from Experiment 23. It depends on the timestep grid only. There is no
top-k budget or age-triggered refresh. Experiment 4 promotes one extra token
when exactly one token is selected to avoid Wan's singleton squeeze.

At each refresh, measure the difference between fresh and reused residuals
under the current input and output head. Combine signed branch differences
with CFG before computing mean absolute error and dividing by the token's
sigma interval. Skipped tokens retain their rate and KV entries.

Look under $SCRATCH/sglang/outputs/sem2/week0/experiment26/ for the run directory.
Open video.mp4 and refresh.svg. The file steps.csv includes the
per-step threshold, token count and timings. The file metrics.json includes
the actual refresh fraction. Selected and priority arrays have shape
[50,21,30,52]. Forced steps use zero placeholders for scores.
Compare against the existing Experiment 12 dense video for the same prompt
and seed. The 51.62% suite average from dense replay is not a runtime target.

Run CPU tests from this folder with `python -B -m unittest -v test_time`.
Set NPZ_SUITE to the Experiment 12 suite folder to include replay checks.

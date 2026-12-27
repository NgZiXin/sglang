# Experiment 19 — Wan timestep budget with historical CFG

Run `sbatch generate.sh` here. One job generates four horse videos with seed 42,
81 frames, 480 x 832, guidance 6 and flow shift 8.

| comparison.mp4 | Left | Right |
| --- | --- | --- |
| Top | dense | raw_e |
| Bottom | poly_e | poly_e0 |

See summary.csv for timings and video errors, each steps.csv for counts and
each run.log for diagnostics.

schedule.txt contains FP32 signals from Wan-AI/Wan2.1-T2V-1.3B-Diffusers
on the Experiment 12 scheduler grid. Regenerate for a different model or grid.
The embedding e is the timestep MLP output and e0 is its SiLU + linear projection.
Each delta is consecutive mean absolute change divided by previous mean absolute
magnitude. The poly columns apply the corresponding Wan 1.3B polynomial from
configs/sample/wan.py (use_ret_steps false for e and true for e0).
Step 1 has no previous value. The negative e polynomial at step 50 is unused.

Steps 1–2 and 49–50 always refresh all tokens. Otherwise refresh
round(N * min(1, alpha * signal)) using the single-step signal and scale in
policy.py. All three schedules average 34.82% including forced steps.
Experiment 4 ranks tokens by historical CFG error rate times sigma distance
since last refresh. No maximum age or accumulated signal.

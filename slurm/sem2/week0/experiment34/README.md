# Experiment 34 — Average age versus periodic full refresh

Submit `sbatch slurm/sem2/week0/experiment34/sweep.sh` from the repository root.
Keep experiments 4, 12 and 26 in the checkout. One H100 job generates four
Street videos at seed 42 using the original absolute CFG policy with alpha
0.5 and lambda 0.023. The initial four steps and final two steps are dense.

For a two-video pilot run
`sbatch slurm/sem2/week0/experiment34/sweep.sh age_1 periodic_4`.
Thresholds below one can trigger on consecutive steps whenever the proposed
skipped fraction alone exceeds the age threshold. Street dense replay gave
94.19%, 89.74%, 63.44% and 67.39% refresh respectively in the four cases.

For each adaptive step, propose a local mask. Tokens in that mask count as
age zero. For all other tokens, use the number of steps since the last actual
refresh. Divide the sum by the total token count. Replace the proposal with
a full refresh if this mean exceeds 0.5, 0.75 or 1.0 in the respective runs.
The periodic control requests full computation on steps 8, 12, ... 48.
Naturally full masks do not count as overrides. No maximum token age applies.

Compare against the existing Experiment 26 Street alpha 0.5 video (local only),
Experiment 30 (KV drift), and the Experiment 33 absolute sweep (lower lambda).
Check summary.csv, each video.mp4 and steps.csv. The proposed mask is specific
to that run's history. Compare steps 9–15, override_steps, the total refresh
fraction, and denoising time. Fixed lambda does not enforce equal work across
policies. Match computation before drawing conclusions about timing alone.

Run `python -B -m unittest -v test_age` from this directory. Optionally set
STREET_NPZ to the Experiment 12 Street seed 42 measurements.npz for dense
replay. That replay cannot capture feedback from stale attention.

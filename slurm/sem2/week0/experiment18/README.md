# Experiment 18 — Global F4 with historical CFG ranking

Run `sbatch slurm/sem2/week0/experiment18/generate.sh` from the cluster checkout.
Keep experiment5 and experiment17 in the same checkout. One job generates dense,
warmup 2 and warmup 4, in that order in comparison.mp4. Each folder also has a
clean video.mp4. Horse, seed 42, 50 steps, CFG 6, two dense final steps, no age cap.

The first four blocks run for every token. Each token stores its conditional
F4 residual at its last update of blocks 5–30. Compute one global D by dividing
the sum of absolute differences by the sum of absolute stored values. Refresh
round(N × min(1, alpha × D)) positions using historical CFG ranking. Only
selected tokens advance their references. There is no age or binary F4 trigger.
Only warmup and tail force full steps. The continuous rule can saturate at 100%.

F4_ALPHA defaults to 3.0 for both cases. Use steps.csv to check global_f4,
requested_fraction and fraction. summary.csv includes active_fraction across
50 steps and common_fraction_5_48. The first four blocks add extra work.

For the offline simulation run
`python replay18.py PATH_TO_EXPERIMENT12_MEASUREMENTS.npz percentages.csv --alpha 3`.
Each oracle applies a 0.10 local CFG MAE tolerance to its own history. The NPZ
contains full-stack reuse errors, so this approximates the middle-stack ranking
and excludes sparse attention feedback. Values in the CSV are percentages.
CPU tests run with `python -B -m unittest -v test_global`.

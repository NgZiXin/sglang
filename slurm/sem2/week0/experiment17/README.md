# Experiment 17 — F4 counts and historical CFG selection

Submit `sbatch slurm/sem2/week0/experiment17/generate.sh`. Keep experiment5
in the same checkout. The run generates four horse videos at seed 42 with
50 steps, CFG 6, two dense warmup steps, two dense final steps and no age cap.

Read comparison.mp4 clockwise from top left as dense, token F4, regional
F4 + historical CFG, global F4 + historical CFG. Each folder also has a clean
video.mp4. Check summary.csv for actual block_fraction and speedup_after_first.

All cached runs execute the first four blocks densely. For each position,
compare the current conditional F4 residual to its last refreshed reference.
Use Experiment 6's two-warmup relative L1 threshold of 0.129405727.
Token F4 directly refreshes the positions above threshold. The hybrids count
those crossings globally or in each of 546 nonoverlapping 3 × 5 × 4 regions.
If 12 of 60 positions cross, refresh the 12 highest historical CFG scores
in that region. This aggregates counts, not raw residuals.

The score extrapolates the last measured guided error per unit sigma times
elapsed sigma. The measurement compares fresh output with the current
head applied to current h4 plus the old h30 − h4 residual, combining signed
branch differences before taking mean absolute values. The mask is shared
across branches. Only refreshed tokens update references and KVs.
Counts match the F4 mask on each run's own history. Different policies can
diverge in compute as histories change. No tuning or extra generations.

For CPU checks run `python -B -m unittest -v test_hybrid`.

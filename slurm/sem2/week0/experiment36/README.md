# Experiment 36 — Are low-error tokens safe KV sources?

Run `sbatch slurm/sem2/week0/experiment36/generate.sh` from the repository root.
One dense Horse video, seed 42, CFG 6, 50 steps, 1 H100 96 GB.
No Experiment 12 files required. Extra attention calls affect timings only.
The dense video is a reference, not a cached generation.

Use steps 15, 20 and 25 as separate cache snapshots. Compare each to steps
1, 2, 4, 6, 8 and 10 later. For each of 30 layers and both CFG branches,
hold current queries and all other KV fixed. Swap the chosen source tokens'
post-RoPE keys and values with those from the snapshot. Compare raw attention
outputs before projection. Never propagate these interventions to another layer.

## How to read the CSV files

- layers.csv contains all 8,640 comparisons. summary.csv averages each gap and
  source group equally over the three anchors, 30 layers and both branches.
- background is the rightmost quarter. horse_box uses approximate rectangles
  from reference video frames 0,4,...,80. These are proxies, not segmentation.
  Check that the generated subject still aligns with those boxes.
- low_cfg and high_cfg split tokens by whether reusing the snapshot's final
  residual under the current output head yields guided output MAE <= 0.10 or
  > 0.10. This is an oracle at the target step, not an online predictor or
  a requirement that every intermediate step be safe.
- Unmatched rows replace the whole group and evaluate all remaining queries.
  For each matched pair we sample equal source counts without replacement
  (smaller group size capped at 25% of all tokens) and evaluate the same queries
  outside both samples. Compare low_cfg_matched versus high_cfg_matched first.
- k_rel and v_rel average per-source L1 change divided by the old token's L1
  magnitude. cfg_mae averages the source tokens' absolute guided error.
- attention_mae is mean absolute error over the evaluated queries.
  attention_rel divides this by their mean absolute fresh output. Fractions
  are stored as decimals. opposite_rel applies this same ratio to horse-box
  queries for background swaps and background queries for horse-box swaps.
  It is blank for CFG groups. Opposite-region queries differ between directions.
- Small relative errors support local KV reuse. A live cache can still accumulate
  error through layers and solver steps. No speedup is measured here.

Run `python -B -m unittest -v test_probe` in this folder for CPU checks.

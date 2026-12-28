# Experiment 27 — Absolute and relative historical CFG

Submit one job from the checkout root with
`sbatch slurm/sem2/week0/experiment27/generate.sh`.
Keep experiment12/prompts.tsv and experiment26/schedule.txt alongside this folder.
The job generates two dense videos sequentially on one H100 using seed 42,
the Experiment 12 harp and street prompts, Wan 2.1 T2V 1.3B, 81 frames,
480 × 832, 50 steps, guidance 6 and shift 8. Horse already has measurements.

Look in $SCRATCH/sglang/outputs/sem2/week0/experiment27/suite_<job>_<suffix>/.
Each prompt gets video.mp4 and measurements.npz. Additional output-head probes
do not enter the solver. Ignore generation timings for cache speedups.

The NPZ contains cfg_mae[1225,32760] for every earlier residual anchor under
the current input and head, and velocity_l1[50,32760] for the fresh guided
velocity. Both are channel means of absolute values after signed CFG mixing.
These are per-token scalars. No full hidden or velocity tensors are stored.
Pairs use one-based step and anchor arrays. Velocity row zero is step one.

## Reading summary.csv

- Compare absolute (0.023) with relative_horse_scale (0.0200618) to check
  whether settings matched on Horse transfer unchanged to the new prompts.
- relative_same_lambda keeps 0.023 despite the change of units.
- relative_matched searches a scalar per prompt to match the absolute refresh
  rate for that prompt. The two 40 rows target 40% on each prompt. These are
  offline controls. Check the achieved rates in the refresh column.
- Compare abs_mae and rel_mae separately. Both average the remaining error
  over all tokens, assigning zero to refreshed tokens. Relative error divides
  by fresh guided velocity magnitude plus 1e-8. Missed columns count skipped
  tokens over the respective 0.10 tolerance as a fraction of all tokens.

Each method updates only refreshed tokens. The measured error divided by
elapsed sigma distance is the stored rate. Predicted error equals that rate
times the new sigma distance. Refresh above lambda / sqrt(e_poly), without
a maximum age. Refresh totals include dense steps 1–4 and 49–50. The file steps.csv and errors cover adaptive steps 5–48. Early covers 5–10,
middle 11–42, late 43–48. Dense replay excludes sparse attention drift.

Re-run with `python3 analyze.py /path/to/suite` or test with
`python -B -m unittest -v test_capture` from this folder.

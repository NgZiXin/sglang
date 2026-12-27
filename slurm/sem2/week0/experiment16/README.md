# Experiment 16 — Historical CFG with no age limit

Run `sbatch slurm/sem2/week0/experiment16/generate.sh` from the cluster repo.
Keep experiment4 and experiment10 alongside this folder. The job reuses
Experiment 10's cfg_sigma implementation with linear sigma extrapolation.

One generation each, shown left to right in comparison.mp4 — dense,
baseline (0.158489), aggressive (0.20). Default horse prompt, seed 42,
50 steps, CFG 6, flow shift 8. Only steps 1–2 and 49–50 force refresh.
No maximum age, tuning, or additional probes.

In summary.csv compare speedup_after_first, latent_rel_l1, rgb_mae and
psnr_db. active_fraction includes all steps. adaptive_fraction covers
steps 3–48. Inspect the videos for motion and detail loss.

## Fixed threshold sweep

Run `sbatch slurm/sem2/week0/experiment16/sweep.sh` for one dense reference
and five cached generations in a new sweep folder. The comparison video
shows dense, 0.158489 and 0.18 across the top, then 0.20, 0.25 and 0.30
across the bottom. All use the same prompt and seed, with no age limit.
The job tests each threshold once. It does not search for a target speedup.

To replace the list, pass distinct positive thresholds as arguments, e.g.
`sbatch slurm/sem2/week0/experiment16/sweep.sh 0.20 0.25 0.35`.
Read cases.json in order for the video layout, left to right in rows of
up to three. Blank tiles pad the final row.

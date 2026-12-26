# Experiment 6 — Does a longer dense warmup help token-wise F4?

From this directory run `sbatch generate.sh` on the cluster. Keep the sibling experiment4 and experiment5 directories available. The driver uses their original generation and cache implementations. One H100 job runs one dense reference and six sequential searches, totalling 7–37 video generations. The Slurm log lists each folder. Each generation writes its own run.log.

The defaults reproduce the horse prompt, seed 42, 50 steps, CFG 6, shift 8 and 81 frames at 480 × 832. Override PROMPT and SEED through the environment for replication. All trials share a temporary dense reference latent. No NPZ files are written.

| Mode | Initial dense steps |
| --- | --- |
| Token F4 relative | 2, 5, 8, 10 |
| Global F4 relative | 2 |
| Historical CFG with sigma distance | 2 |

All cached cases keep two dense final steps and a maximum age of ten. Each starts at threshold 0.158489. Every trial uses one fixed threshold throughout generation. Between generations the driver increases the threshold for excess work and decreases it for insufficient work, first by a factor of 1.5, then by geometric bisection once bracketed. It stops at the first trial within 41–43% of dense block work or after six attempts. Quality never enters selection. Work may vary non-monotonically.

F4 work is (4 + 26 × active fraction including padding) / 30. Historical CFG uses the active fraction across all 30 blocks. With warmup 10, steps 1–10 and 49–50 plus at least three age refreshes per token imply a minimum of 39.33%. The 42% target leaves room for adaptive decisions. Compare actual timing separately.

## Reading the output

Under `$SCRATCH/sglang/outputs/sem2/week0/experiment6/<job>_<suffix>/` inspect these files.

- summary.csv contains dense and the closest observed trial per case. Check matched and gap_pp before comparing. A False row missed the target.
- fixed_threshold.csv compares all cases at 0.158489. Use this to see how much extra work longer warmups add.
- trials.csv retains every attempt. Each folder contains the video, timings, metrics and steps.csv. early_active covers steps 1–10 and later_active covers 11–48.

Compare latent_rel_l1, rgb_mae and psnr_db across matched F4 rows and against the baselines. Check speedup_after_first for runtime excluding initialization. Improvement at fixed threshold alone could come from extra computation. Replicate on other prompts and seeds before generalizing.

Run `python test_sweep.py -v` with CPU PyTorch to check the refresh boundaries, launcher, search and synthetic aggregation.

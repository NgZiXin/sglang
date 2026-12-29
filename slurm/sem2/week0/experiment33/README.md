# Experiment 33 — Lower lambda for Street, seed 42

Each submission tests alpha 0.5 and 1 independently in one H100 job.
Run from the checkout root. Keep experiments 4, 12, 26 and 28 alongside this folder.

- `sbatch slurm/sem2/week0/experiment33/sweep.sh` uses absolute historical CFG (Experiment 26).
- `sbatch slurm/sem2/week0/experiment33/sweep.sh relative` uses relative historical CFG (Experiment 28).

Each job generates 4–8 cached videos, 2–4 per exponent. Lambda stays fixed
within a generation. The initial values are 0.020 and 0.016 for alpha 0.5
and 0.0040 and 0.0032 for alpha 1. Both searches target Experiment 30's
63.904945% total refresh, including the four warmup and two final dense
steps. No age, drift or periodic overrides. The policy can still select all tokens.

If needed, interpolate using each exponent's observed refresh rates including
its original Street result. Stop after a match within 0.5 percentage points
or four runs for that exponent. Only refresh rate determines selection.
The absolute alpha 0.5 sweep keeps Experiment 30's signal and exponent fixed.
The other variants also change the threshold schedule or error normalization.

See summary.csv in $SCRATCH/sglang/outputs/sem2/week0/experiment33/sweep_*.
One row per exponent is marked closest=1. Check gap_pp before interpreting
a comparison as matched. Compare videos, steps 9–15 and denoising time with
the existing Street runs. Matched token counts can have different runtimes.

Run `python -B -m unittest -v test_sweep` here with TOKEN_SIGNAL set to
absolute or relative to check each backend in a separate process.

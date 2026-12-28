# Experiment 20 — random token selection

Run `sbatch generate.sh` here. The four cases are dense, raw_e, poly_e and
poly_e0 in reading order in comparison.mp4. Compare each sparse result with
the same budget in Experiment 19. Both use the horse prompt and seed 42,
four warmup and two final full steps, 46% overall refresh and no age cap.

At each partial step choose K of the 32,760 tokens uniformly without replacement.
An isolated generator uses seed 123 plus the zero-based step. All budgets share
the same permutation per step. Both CFG branches use the same mask. Historical
error probes are disabled, so timings also reflect the saved probe overhead.

Each sparse folder includes selected.npy, a boolean array indexed by
[denoising step, latent time, row, column] with shape (50, 21, 30, 52).
True means recomputed. The summary and steps CSVs report quality, timing and
counts. One random draw per step makes this a smoke test.

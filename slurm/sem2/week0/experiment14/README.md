# Experiment 14 — Does the current timestep-conditioned head help?

Run `sbatch slurm/sem2/week0/experiment14/generate.sh` from the cluster checkout.
One dense Wan2.1 T2V 1.3B generation, horse prompt, seed 42, 50 steps, CFG 6,
shift 8, 81 frames at 480 × 832. PROMPT and SEED can override the defaults.
Only the unmodified dense prediction enters the solver. Extra head evaluations
make capture timings unsuitable for estimating cache speedup.

## Reading the results

Start with summary.csv, gap 0, phase all (steps 3–48). The shared asynchronous
history refreshes at steps 1 and 2, then when A exceeds 0.158489, with no age
limit. A single selected token also refreshes its cyclic neighbour as in
Experiment 12. Steps 49 and 50 are dense and excluded from scoring.
All methods see the same history. Each positive gap g uses anchor a=t-g
and previous observation p=a-1. Compare gaps over the common steps 10–48.

Let R=h30-x, H be the timestep-conditioned output head, and
k=(sigma[a]-sigma[t])/(sigma[p]-sigma[a]). Each difference below is
computed separately for both branches. Combine signed differences as
u+6(c-u) before taking the per-token mean absolute value.

- truth measures H_t(h30_t) minus H_t(x_t+R_a).
- A scales the measured historical CFG error at a by k.
- head_only repeats that measurement under H_t instead of H_a, using
  H_t(h30_a) minus H_t(x_a+R_p), then scales by k. Compare with A to
  isolate output modulation at fixed historical states.
- B uses H_t(z+k(R_a-R_p)) minus H_t(z), with z=x_a+R_a.
- C uses the same vector extrapolation with z=x_t+R_a. Compare with B
  to isolate current input. Comparing B to head_only also changes where
  the residual difference is evaluated and how it is scaled.

Lower mae means closer predicted error. Bias is prediction minus truth.
active_pct counts scores above 0.158489 before singleton handling.
matched_pct uses A's refresh count each step, including singleton handling.
At that count each method ranks its own scores. remaining is the sum of
unrefreshed true errors divided by all tokens. missed_pct counts unrefreshed
tokens with truth above 0.1 as a percentage of all tokens. Positive gains
indicate lower error than A. Each step receives equal weight.

measurements.npz stores per-token scalar scores and truth indexed by step
and gap plus metadata. Hidden vectors are temporary. Rebuild CSVs with
`python analyze.py PATH_TO/measurements.npz`. Run CPU checks with
`python -B -m unittest -v test_capture`. This is a local dense replay
without sparse KV interactions or solver feedback from cache reuse.

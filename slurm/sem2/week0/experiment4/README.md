# Experiment 4 — Sparse Wan inference with token-local refreshes

From the cluster checkout, submit one six-run comparison.

    cd slurm/sem2/week0/experiment4
    sbatch generate.sh

One H100, one video, Wan2.1 T2V 1.3B, eager FlashAttention, 50 denoising
steps, guidance 6, flow shift 8, 81 frames, 480x832, 16 fps. All cases keep
the configured SGLang solver. The default prompt is the horse with seed 42.
The script uses the existing slurm/common.sh and logs a unique folder under
$SCRATCH/sglang/outputs/sem2/week0/experiment4. No SGLang source edits.

## Cases

* dense runs the original denoising loop without sparse hooks.
* fixed refreshes every INTERVAL steps (2). All tokens start together,
  so this baseline alternates full and skipped computations.
* middle_step and middle_sigma measure mean absolute change in the
  conditional residual since that token's last refresh. Both use
  MIDDLE_THRESHOLD (0.063096).
* cfg_step and cfg_sigma measure guided MAE between the current
  prediction and the prediction using the previous residual at the current
  input and head. Both use CFG_THRESHOLD (0.158489). The extra head
  evaluation covers only refreshed tokens.

Each signal is divided by the elapsed distance between a token's last
two refreshes, then multiplied by its current distance from the latest
refresh. The step variants use elapsed denoising steps. The sigma variants
use absolute scheduler sigma differences. Refresh when the result exceeds
the threshold. Both variants of a signal share a threshold so only the
distance calculation changes within each pair.

The thresholds are starting points from the offline sweep, not matched
compute budgets. Actual gaps and observations depend on earlier sparse
decisions. WARMUP=2 initial dense steps bootstrap the history. TAIL=2 final
dense steps and MAX_AGE=10 limit stale entries. These count within the
50-step run. Use WARMUP >= 2, TAIL >= 0, WARMUP + TAIL <= 50, and
1 <= INTERVAL <= MAX_AGE. Example overrides:

    MIDDLE_THRESHOLD=0.04 CFG_THRESHOLD=0.10 sbatch --export=ALL generate.sh

For a full-refresh sanity check use WARMUP=50 TAIL=0. Compare all six
videos and latent errors for agreement before interpreting speed.

## Sparse execution

Each step uses one shared token mask for both CFG branches and independent
per-branch KV and whole-stack residual buffers. Active tokens keep their
original rotary positions. Each layer updates active K/V rows after RoPE,
then runs A queries against all N cached keys and values. Its cross-attention
and MLP also see only A tokens. Empty steps bypass the transformer block
computations. A singleton selection includes one extra oldest token because
Wan squeezes length-one sequences. This is logged under promoted.

The full output head processes exact active hidden states and current
patch embeddings plus each skipped token's last residual. Rates and refresh
timestamps update only for active tokens after both CFG branches return.
The resulting prediction actually advances the scheduler. Full refreshes
refresh cached features but cannot undo earlier latent drift.

## Reading results

Start with summary.csv. speedup_after_first compares steps 2–50 on
both sides to reduce sensitivity to startup. sigma_minus_step.csv gives
the sigma result minus the step result within each signal. Negative time
or error differences favor sigma. Positive PSNR differences favor sigma.
delta_active_fraction is a fraction, so 0.05 means five percentage points.
Check this difference before interpreting a change in speed or fidelity.

The summary includes all completed runs. It reports actual mean active fraction, full/empty
steps, peak allocated GPU memory during denoising, total denoising-step
time, speedup versus dense, final latent MAE and relative L1, decoded RGB
MAE on [0,1] and PSNR in dB. The reference latent is temporary. No NPZ files
or per-token activations are retained. Each case includes video.mp4,
perf.json, run.log, metrics.json, activity.csv and steps.csv (counts plus
timing). Sparse modes also have refreshes.csv, a histogram of how many times
individual tokens were computed. Summary is rebuilt after each case.

The time measurement includes selection, KV updates, extra head probes and
GPU synchronization in the measured steps. It excludes model loading, VAE
decoding and video comparison. Timings are single trials. RGB comparisons
include encoding effects. They measure fidelity to a seeded reference and
do not establish perceptual quality. Inspect the videos as well.

    python3 compare.py /path/to/completed/job
    python3 -B test_sparse.py -v

CPU tests use PyTorch and NumPy. The cluster comparison also uses imageio
with its FFmpeg plugin. The CPU toy model checks the cache mechanics and
does not exercise the SGLang CUDA kernels.

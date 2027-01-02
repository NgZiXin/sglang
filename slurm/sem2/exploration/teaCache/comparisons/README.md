# Wan 2.1 TeaCache comparison

From this directory in the cluster checkout, submit one serial H100 job.

```bash
sbatch generate.sh
```

The job uses ../../../common.sh and the existing SGLang environment with NumPy and OpenCV. Keep baseline, experiment7 and experiment15 in the same checkout. The job prints its output directory and scores all videos automatically. The default directory is `/mnt/scratch/n/$USER/sglang/outputs/sem2/exploration/teaCache/comparisons/<job_id>`.

To inspect the commands without running the model or to run CPU tests in the activated environment, use

```bash
python3 benchmark.py /tmp/preview --dry-run
python3 test_comparison.py
```

To resume an interrupted job, supply the absolute output directory of the earlier job. Completed cases with matching commands are reused. Use a new directory after changing the model, environment or runners. Avoid concurrent writers. A resumed job may run on another physical GPU.

```bash
COMPARISON_DIR=/absolute/path/to/previous/job sbatch generate.sh
```

To rescore existing outputs, run `python3 compare.py /absolute/path/to/job` in the activated environment.

## Design

Each of six prompts gets one full reference and three thresholds (0.04, 0.06, 0.08) for each method. The full reference uses the baseline launcher with SGLang's default disabled cache. Only vanilla passes --enable-teacache. Experiment 15 uses its own controller with the inherited experiment 7 defaults, including 10 warmup steps, refresh interval 8 and alpha 1. Each generation uses a fresh CLI process. The prompt order alternates which method runs first at each threshold.

All 42 runs use Wan2.1-T2V-1.3B-Diffusers, seed 42, 832 × 480, 81 frames at 16 fps, 50 steps, CFG 6, flow shift 8 and FlashAttention. Each case directory contains video.mp4, perf.json, run.log and a completion record. Tokenwise cases retain the runner diagnostics.

## Reading the results

- **runs.csv** contains 42 rows. **summary.csv** contains seven equally weighted six-prompt means. Full-reference quality fields are blank.
- **paired.csv** compares tokenwise against vanilla for each matching prompt and threshold. **paired_summary.csv** averages those comparisons by threshold. Speedup is vanilla time divided by tokenwise time. Positive seconds saved favor tokenwise. Quality deltas are tokenwise minus vanilla.
- **denoise_s** sums synchronized SGLang step durations for steps 2–50. **mean_step_ms** averages those 49 steps. **steps_11_50_s** isolates the post-calibration period. Step 1 is recorded separately. Speedup versus full uses the matching prompt's steps 2–50. These timings exclude loading, encoding, decoding and file I/O outside the denoising steps.
- **PSNR** uses pooled pixel MSE over all frames and three channels with peak 255. **SSIM** averages valid 7 × 7 uniform windows with sample covariance over channels and frames. Higher is better for both.
- **Temporal MAE** averages the absolute difference between corresponding consecutive-frame changes in the two videos, normalized by 255. Lower indicates closer agreement with the reference's frame changes.

Quality measures compare decoded MP4s, so they include compression effects. They measure similarity to the full generation. A single seed and a single timing per case do not establish run-to-run variability.

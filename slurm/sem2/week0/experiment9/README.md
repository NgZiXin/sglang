# Experiment 9 — SemCache concepts with historical CFG

Run `sbatch generate.sh` from this directory on the cluster. Keep ../experiment4/token_cache.py available. One job runs six generations on a single H100. The defaults repeat Experiment 8's horse prompt, seed 42, Wan2.1 T2V 1.3B, 480 × 832, 81 frames at 16 fps, 50 steps, CFG 6 and flow shift 8. Every cached case has two dense initial steps and two dense final steps. Steps 3–48 have no age-triggered refreshes. No full transformer blocks are mandatory on adaptive steps.

## Comparison video layout

| Left | Centre | Right |
| --- | --- | --- |
| Dense | Historical CFG | Motion only |
| CFG + PSA | CFG + motion | CFG + PSA + motion |

Compare cfg_sigma with cfg_psa and cfg_motion with cfg_both for the prompt threshold effect. Compare cfg_sigma with cfg_motion and cfg_psa with cfg_both for motion gating. Motion alone refreshes all tokens of selected frames. The gated CFG variants only refresh selected-frame tokens whose historical error estimate exceeds the threshold. In every variant, a singleton decision promotes the next token cyclically for Wan, independently of age.

## Adaptation of the supplied SemCache paper

The paper's Eq. 8 uses a current output unavailable for skipped tokens. This experiment retains Experiment 4's per-token historical guided error rate times elapsed scheduler sigma distance. It tests the two SemCache mechanisms with that online estimate. It does not reproduce the paper's reported speedups or exact algorithm.

- Prompt Semantic-Aware (PSA), Eqs. 3–7. On complete refreshes from step two onward, average the conditional cross-attention inputs and outputs separately across blocks 1–5, 13–17 and 26–30. Use signed relative Frobenius norm change with tanh scaling and half the cosine distance. Combine with the paper's Wan weights 0.2 and 0.8. Only completed full steps enter the running mean used in future decisions. Partial steps never supply biased samples.
- The conversion to CFG units is experimental. Multiply CFG_THRESHOLD (default 0.158489) by clamp(running PSA / 0.4, 0.5, 2). The reference 0.4 is the direction contribution at zero cosine and zero magnitude change. PSA_SCALE defaults to 1. A higher threshold permits more reuse. A single prompt cannot establish prompt adaptivity. Replicate with static and high-motion prompts and multiple seeds.
- Temporal Motion Metric (TMM), Eqs. 9–10. Use the current pre-patch latent, with adjacent-frame L2 difference divided by the sum of the two frame norms plus 1e-8. Select scores strictly above the 80th percentile across 20 transitions (MOTION_RATIO defaults to 0.20). The first frame shares the second frame's decision. Ties and this boundary rule affect counts. This measures latent change, which may include noise and camera motion.
- PROMPT, SEED, CFG_THRESHOLD, PSA_SCALE and MOTION_RATIO can be set through the environment. This is a fixed-parameter comparison. Check measured computation and runtime before attributing a quality difference to a signal.

## Outputs

The log prints the run directory under `$SCRATCH/sglang/outputs/sem2/week0/experiment9`. Inspect comparison.mp4 for rider and leg artifacts, then the originals. summary.csv reports timing, error, refresh dispersion and ages. Use speedup_after_first to reduce initialization bias. Generation keeps a temporary dense reference latent and removes it on exit. No NPZ files are saved.

- psa.csv records full-step samples. thresholds.csv shows the actual threshold and running semantic score on adaptive steps.
- motion.csv gives per-step, per-frame score, cutoff and eligibility. Join with frame_activity.csv by step and frame. A gated-out frame can still refresh due to singleton promotion or a forced warmup or tail step. Check promoted in steps.csv.
- heatmap.png and spatial.csv give refresh counts across the 21 latent frames. Read the sheet left to right, seven frames per row. Blue is zero refreshes and red is 50. ages.csv counts token-steps at each age after the refresh decision.

Run `python -B test_sem.py -v` with CPU PyTorch, NumPy, Pillow, imageio and imageio-ffmpeg for synthetic verification. Rebuild a completed report with `python compare.py /path/to/job_folder`.

- experiment1: Basic Token Tea Cache Experiment with threshold 0.08
- experiment2: Basic Token Tea Cache Experiment with threshold 0.04
- experiment3: Token Tea Cache Experiment with full refresh at interval K = 8
- experiment4: Token Tea Cache Experiment with full refresh at interval K = 8 and NO max clamping of sensitivity
- experiment5: Token Tea Cache Experiment with full refresh at interval K = 8 and split cond and uncond sensitivity estimation and accumulation
- experiment6: Token Tea Cache Experiment with full refresh at interval K = 8 and shared mask using normalized CFG-weighted cond/uncond sensitivity
- experiment7: Token Tea Cache Experiment with full refresh at interval K = 8, shared mask using normalized CFG-weighted cond/uncond sensitivity, and online sensitivity recalibration at every full recompute step using the last full recompute step
- experiment8: Token Tea Cache Experiment copied from experiment7, using max(dim=-1) instead of mean(dim=-1) in online sensitivity recalibration
- experiment9: Experiment 6 with accumulated absolute velocity changes during warmup. Sensitivity stays fixed after step 10, including across full refreshes every 8 steps.
- experiment10: Experiment 7 with the same accumulated velocity estimator during warmup and at every subsequent full recomputation. Each valid recalibration replaces the previous map by default.

### Experiments 9 and 10

For each token and CFG branch, between successive full steps $p$ and $t$, use

$$
s_{p\to t,i} =
\frac{\sum_{k=p+1}^{t}\|v_{k,i}-v_{k-1,i}\|_1}
{\max(\|v_{p,i}\|_1,\epsilon)\,\left(\sum_{k=p+1}^{t}\delta_k+\epsilon\right)}.
$$

The implementation uses feature means in both L1 terms. Each step contributes its projected velocity, including approximate predictions for inactive tokens. The reference velocity stays fixed at step $p$. A partial recomputation does not reset the interval. Both experiments average valid warmup samples per branch, combine them with normalized CFG weights and clamp to $[0.001,1]$. Experiment 10 carries any unfinished interval across the warmup boundary.

Run either command from the repository root. Each job generates two videos sequentially with the same prompt and seed.

```bash
sbatch slurm/sem2/exploration/teaCache/experiment9/generate.sh
sbatch slurm/sem2/exploration/teaCache/experiment10/generate.sh
```

Each job writes a video, sensitivity arrays, step metrics and logs to each of `threshold_0.04/` and `threshold_0.08/` under `$SCRATCH/sglang/outputs/sem2/exploration/teaCache/experiment<N>/<job_id>/`.


- experiment1: Basic Token Tea Cache Experiment with threshold 0.08
- experiment2: Basic Token Tea Cache Experiment with threshold 0.04
- experiment3: Token Tea Cache Experiment with full refresh at interval K = 8
- experiment4: Token Tea Cache Experiment with full refresh at interval K = 8 and NO max clamping of sensitivity
- experiment5: Token Tea Cache Experiment with full refresh at interval K = 8 and split cond and uncond sensitivity estimation and accumulation
- experiment6: Token Tea Cache Experiment with full refresh at interval K = 8 and shared mask using normalized CFG-weighted cond/uncond sensitivity
- experiment7: Token Tea Cache Experiment with full refresh at interval K = 8, shared mask using normalized CFG-weighted cond/uncond sensitivity, and online sensitivity recalibration at every full recompute step using the last full recompute step
- experiment8: Token Tea Cache Experiment copied from experiment7, using max(dim=-1) instead of mean(dim=-1) in online sensitivity recalibration
- experiment9: Copied from experiment6. Each branch takes the per-token maximum (`amax(dim=0)`) over sensitivity samples from steps 5–10 before combining the branches with normalized CFG weights. Python and Bash syntax checks passed. GPU run pending.


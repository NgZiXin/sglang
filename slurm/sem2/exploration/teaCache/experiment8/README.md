# Token-Wise TeaCache Experiment 8 (Periodic Full Refresh K=8 + Online Sensitivity Recalibration with Max Reduction)

Copy of `experiment7` that changes the per-token velocity change reduction inside `_recalibrate_sensitivity` from `mean(dim=-1)` to `max(dim=-1).values`:

```python
token_rel_dv = (cur_v - prev_v).abs().max(dim=-1).values / (
    prev_v.abs().max(dim=-1).values.clamp_min(self.eps)
)
```

All other defaults match `experiment7`.

## Submit

From the SGLang repo root on the cluster:

```bash
sbatch slurm/sem2/exploration/teaCache/experiment8/generate.sh
```

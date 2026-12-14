# CHAI with per-step feature reuse

Submit from the repository root:

```bash
sbatch slurm/week15/chai_reuse_per_step/wan_chai_kv_vbench.sh
```

A runs the original 50-step flow-shift-8 schedule and records block-0 K/V
at steps 2, 6, 11, 16, separately for positive and negative CFG branches.
B uses these exact sigma/timestep pairs from A (no second flow shift):

```text
999, 997, 994, 992, 989, 986, 983, 980, 976, 973,
969, 965, 962, 957, 953, 949, 923, 888, 842, 774, 666, 470
```

Full transformer computation occurs at 999, 997, 986, 969, 949, 923, 888,
842, 774, 666, 470. Only 997, 986, 969, 949 receive A's block-0 K/V.
At the other 11 steps, all transformer blocks are skipped. Given the current
patch embedding `h`, their output is approximated as `h + last_residual`,
where `last_residual = full_stack_output - full_stack_input` from the most
recent full computation for the same CFG branch. Reused steps do not update
the residual. This is a fixed schedule inspired by TeaCache's residual reuse;
there is no adaptive threshold or extrapolation.

Patch embedding, timestep conditioning, output normalization/projection,
CFG combination and the UniPC scheduler still run at every B step. UniPC
retains its usual multistep history. Thus B has 22 solver steps and 11 full
transformer evaluations (22 branch calls). Smaller solver steps with stale
features are an approximation; video quality and speed need GPU evaluation.

The experiment patches Wan classes only within its own worker process and
restores them after each request. Existing experiments/runtime files are unchanged.
Single-GPU eager execution and both CFG branches are required, as in the reference.

Outputs include videos, `experiment.json`, `summary.csv`, normal A KV audit,
`b_chai_kv_kv.json` (22 actual block-0 calls, 8 KV replacements), and
`b_feature_reuse.json` (each branch's compute/reuse decision and source step).

Inspect the schedule without loading Torch:

```bash
python3 slurm/week15/chai_reuse_per_step/wan_chai_kv_vbench.py --output-dir /tmp/chai-plan --dry-run
python3 -m unittest discover -s slurm/week15/chai_reuse_per_step -p 'test_*.py'
```

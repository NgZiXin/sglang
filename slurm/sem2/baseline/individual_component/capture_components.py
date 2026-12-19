"""Instrument a single Wan2.1 generation in the CLI process and spawned worker."""
import csv
import functools
import math
import os
from pathlib import Path

import torch

NAMES = ("self_attention", "cross_attention", "mlp")
BRANCHES = ("conditional", "unconditional")


def ratio(a, b):
    return a / b if b else math.nan


def cosine_terms(a, b):
    # One vector across all tokens and channels. Keep reductions on device.
    return (a * b).sum(), torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)


def cosine(dot, a_norm, b_norm):
    if not a_norm or not b_norm:
        return math.nan
    return max(-1.0, min(1.0, dot / (a_norm * b_norm)))


def measure(previous, current):
    """States are [input, after SA, after CA, after MLP, ...] in model dtype."""
    if len(previous) != len(current) or (len(current) - 1) % 3:
        raise ValueError("Unexpected number of residual boundaries")
    old_residual = previous[-1].float() - previous[0].float()
    new_residual = current[-1].float() - current[0].float()
    backbone_terms = cosine_terms(old_residual, new_residual)
    residual_delta = new_residual - old_residual
    del old_residual, new_residual
    sign = residual_delta.sign()
    total = residual_delta.abs().sum()
    values = []
    for i in range(1, len(current)):
        old = previous[i].float() - previous[i - 1].float()
        new = current[i].float() - current[i - 1].float()
        change = new - old
        values.extend((old.abs().sum(), change.abs().sum(), (sign * change).sum()))
        values.extend(cosine_terms(old, new))

    # Transfer only scalar measurements, once per branch and step.
    total, *data = torch.stack([total, *backbone_terms, *values]).tolist()
    if not all(map(math.isfinite, [total, *data])):
        raise ValueError("Non-finite component measurement")
    residual_cosine = cosine(*data[:3])
    rows = []
    for i in range(len(current) - 1):
        offset = 3 + 6 * i
        old, diff, signed, dot, a_norm, b_norm = data[offset:offset + 6]
        rows.append(dict(block=i // 3 + 1, component=NAMES[i % 3],
                         previous_l1=old, diff_l1=diff, relative_l1=ratio(diff, old),
                         signed_l1=signed, cosine_similarity=cosine(dot, a_norm, b_norm)))
    error = sum(row["signed_l1"] for row in rows) - total
    scale = sum(row["diff_l1"] for row in rows)
    if abs(error) > 1e-5 * max(total, scale, 1):
        raise ValueError(f"Residual attribution mismatch: {error}")
    summary = []
    for name in NAMES:
        group = [row for row in rows if row["component"] == name]
        valid = [r["relative_l1"] for r in group if math.isfinite(r["relative_l1"])]
        cosines = [r["cosine_similarity"] for r in group if math.isfinite(r["cosine_similarity"])]
        signed = sum(r["signed_l1"] for r in group)
        summary.append(dict(component=name, valid_blocks=len(valid),
                            mean_relative_l1=ratio(sum(valid), len(valid)),
                            signed_l1=signed, residual_diff_l1=total,
                            contribution_pct=ratio(100 * signed, total),
                            closure_error=error, residual_cosine_similarity=residual_cosine,
                            valid_cosine_blocks=len(cosines),
                            mean_cosine_similarity=ratio(sum(cosines), len(cosines))))
    return rows, summary


class Recorder:
    def __init__(self, folder, steps):
        self.folder = Path(folder)
        self.steps = steps
        self.history = {}
        self.counts = dict.fromkeys(BRANCHES, 0)

    def record(self, model, ctx, run):
        batch = ctx.forward_batch
        if batch.is_warmup:
            return run()
        if batch.enable_teacache or batch.enable_spectrum:
            raise ValueError("Disable caching for the baseline")
        branch = BRANCHES[int(batch.is_cfg_negative)]
        step = int(ctx.current_timestep) + 1
        if step != self.counts[branch] + 1 or step > self.steps:
            raise ValueError(f"Unexpected {branch} step {step}")

        states = []
        handles = []

        def initial(module, args):
            x = args[0]
            if x.ndim == 4:
                x = x.squeeze(1)
            if x.ndim != 3 or x.shape[0] != 1:
                raise ValueError(f"Expected one video, got {x.shape}")
            states.append(x.detach().clone())

        def after_norm(module, args, output):
            # Wan casts the residual back to block input dtype after each fused norm.
            states.append(output[1].detach().to(dtype=states[0].dtype, copy=True))

        def after_block(module, args, output):
            states.append(output.detach().clone())

        try:
            handles.append(model.blocks[0].register_forward_pre_hook(initial))
            for block in model.blocks:
                for norm in (block.self_attn_residual_norm, block.cross_attn_residual_norm):
                    handles.append(norm.register_forward_hook(after_norm))
                handles.append(block.register_forward_hook(after_block))
            result = run()
        finally:
            for handle in handles:
                handle.remove()
        if len(states) != 1 + 3 * len(model.blocks):
            raise RuntimeError("Missing block updates, check cache and compilation settings")
        if step > 1:
            details, summary = measure(self.history[branch], states)
            for filename, rows in (("blocks.csv", details), ("steps.csv", summary)):
                path = self.folder / filename
                with path.open("a", newline="") as stream:
                    writer = csv.DictWriter(stream, ["branch", "step", *rows[0]])
                    if stream.tell() == 0:
                        writer.writeheader()
                    for row in rows:
                        writer.writerow(dict(branch=branch, step=step, **row))
        if step == self.steps:
            self.history.pop(branch, None)
        else:
            self.history[branch] = states
        self.counts[branch] = step
        return result


def install():
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
        WanTransformer3DModel, get_forward_context,
    )

    original = WanTransformer3DModel.forward
    recorder = Recorder(os.environ["COMPONENT_DIR"], int(os.environ["COMPONENT_STEPS"]))

    @functools.wraps(original)
    def wrapped(model, *args, **kwargs):
        return recorder.record(model, get_forward_context(),
                               lambda: original(model, *args, **kwargs))

    WanTransformer3DModel.forward = wrapped


if __name__ in ("__main__", "__mp_main__"):
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()

"""Measure one-step F1..8 B0 counterfactuals on a single uncached Wan run."""
import csv
import functools
import os
from pathlib import Path

import torch


def relative(value, reference):
    a, b = value.float(), reference.float()
    return (a - b).abs().mean() / b.abs().mean()


def guided(cond, uncond):
    return uncond + 6.0 * (cond - uncond)


def measure(old, new, head):
    # Boundaries are [input, after 1, ..., after 8, after final block].
    whole = relative(new[-1] - new[0], old[-1] - old[0])
    for n in range(1, 9):
        probe = relative(new[n] - new[0], old[n] - old[0])
        cached = old[-1] - old[n]
        tail = relative(new[-1] - new[n], cached)
        approx = new[n] + cached
        yield probe, whole, tail, relative(approx, new[-1]), head(approx)


class Recorder:
    def __init__(self, folder):
        self.path = Path(folder) / "steps.csv"
        self.history = {}
        self.pending = {}
        self.last_velocity = None

    @torch.no_grad()
    def record(self, model, ctx, run):
        batch = ctx.forward_batch
        if batch.is_warmup:
            return run()
        if batch.enable_teacache or batch.enable_spectrum or len(model.blocks) <= 8:
            raise ValueError("Expected uncached Wan with more than eight blocks")
        branch = "uncond" if batch.is_cfg_negative else "cond"
        step = int(ctx.current_timestep) + 1
        prev, old = self.history.get(branch, (0, None))
        if step != prev + 1 or branch in self.pending:
            raise RuntimeError(f"Unexpected {branch} call at step {step}")

        states, modulation, output = [], [], []
        handles = []

        def initial(module, args):
            x = args[0]
            if x.ndim == 4:
                x = x.squeeze(1)
            if x.ndim != 3 or x.shape[0] != 1:
                raise ValueError(f"Expected a single video, got {x.shape}")
            states.append(x.detach().clone())

        def save_block(module, args, result):
            states.append(result.detach().clone())

        def save_norm(module, args):
            modulation.append(args[1:])

        def save_projection(module, args, result):
            # Unpatchify only permutes elements, so all L1 metrics are unchanged.
            output.append(result[0].detach().clone())

        try:
            handles.append(model.blocks[0].register_forward_pre_hook(initial))
            for i in (*range(8), -1):
                handles.append(model.blocks[i].register_forward_hook(save_block))
            handles.append(model.norm_out.register_forward_pre_hook(save_norm))
            handles.append(model.proj_out.register_forward_hook(save_projection))
            result = run()
        finally:
            for handle in handles:
                handle.remove()
        if len(states) != 10 or len(modulation) != 1 or len(output) != 1:
            raise RuntimeError("Missing Wan boundaries. Check caching and compilation.")

        def head(x):
            return model.proj_out(model.norm_out(x, *modulation[0]))[0]

        if step == 1:
            torch.testing.assert_close(head(states[-1]), output[0])
        trials = list(measure(old, states, head)) if old is not None else []
        self.history[branch] = step, states
        self.pending[branch] = output[0], trials
        if len(self.pending) == 2:
            self.finish_step(step)
            self.pending.clear()
        return result

    def finish_step(self, step):
        cond, positive = self.pending["cond"]
        uncond, negative = self.pending["uncond"]
        exact = guided(cond, uncond)
        if step > 1:
            change = relative(exact, self.last_velocity)
            rows = []
            for c, u in zip(positive, negative, strict=True):
                rows.append(torch.stack([
                    *c[:4], relative(c[4], cond), *u[:4], relative(u[4], uncond),
                    change, relative(guided(c[4], u[4]), exact),
                ]))
            data = torch.stack(rows).tolist()
            keys = ["probe", "whole", "tail", "hidden_error", "output_error"]
            with self.path.open("x" if step == 2 else "a", newline="") as f:
                writer = csv.writer(f)
                if step == 2:
                    writer.writerow(["step", "fn"] + [
                        f"{b}_{k}" for b in ("cond", "uncond") for k in keys
                    ] + ["cfg_change", "cfg_error"])
                for n, row in enumerate(data, 1):
                    writer.writerow([step, n, *row])
        self.last_velocity = exact


def install():
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
        WanTransformer3DModel, get_forward_context,
    )

    original = WanTransformer3DModel.forward
    recorder = Recorder(os.environ["FN_DIR"])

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

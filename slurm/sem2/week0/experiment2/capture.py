"""Dense F0-F8 B0 boundary capture for cache invalidation timing."""
import functools
import os
from collections import deque
from pathlib import Path

import torch

from error_study import FRONTS, GAPS, HORIZON, Study


def mae(x, y):
    return (x.float() - y.float()).abs().mean(-1).flatten()


class Recorder:
    def __init__(self):
        self.path = Path(os.environ["TIMING_DIR"])
        self.scale = float(os.getenv("TIMING_CFG", "6"))
        self.steps = int(os.getenv("TIMING_STEPS", "50"))
        self.history = {b: deque(maxlen=HORIZON) for b in ("cond", "uncond")}
        self.pending = {}
        self.study = None
        self.step = 0

    @torch.no_grad()
    def record(self, model, ctx, run):
        batch = ctx.forward_batch
        if batch.is_warmup:
            return run()
        if batch.enable_teacache or batch.enable_spectrum:
            raise ValueError("Need a dense run")
        branch = "uncond" if batch.is_cfg_negative else "cond"
        step = int(ctx.current_timestep) + 1
        if step != self.step + 1 or branch in self.pending:
            raise RuntimeError(f"Expected sequential, separate CFG calls: {step=} {branch=}")
        if self.study is None:
            self.study = Study(self.path, self.steps, batch.scheduler.sigmas)
        if len(model.blocks) <= max(FRONTS):
            raise ValueError("Need more than eight transformer blocks")
        states, params, exact, handles = {}, [], [], []

        def initial(module, args):
            x = args[0]
            if x.ndim == 4:
                x = x.squeeze(1)
            if x.ndim != 3 or x.shape[0] != 1:
                raise ValueError(f"Expected one video, got {x.shape}")
            states[0] = x.detach().clone()

        def boundary(n):
            def save(module, args, out):
                states[n] = out.detach().clone()
            return save

        def modulation(module, args):
            params.append(args[1:])

        def projected(module, args, out):
            exact.append(out[0].detach().clone())

        try:
            handles.append(model.blocks[0].register_forward_pre_hook(initial))
            for n in FRONTS[1:]:
                handles.append(model.blocks[n-1].register_forward_hook(boundary(n)))
            handles.append(model.blocks[-1].register_forward_hook(boundary(-1)))
            handles.append(model.norm_out.register_forward_pre_hook(modulation))
            handles.append(model.proj_out.register_forward_hook(projected))
            result = run()
        finally:
            for handle in handles:
                handle.remove()

        if len(states) != len(FRONTS) + 1 or len(params) != 1 or len(exact) != 1:
            raise RuntimeError("Missing dense Wan boundaries")

        def head(x):
            return model.proj_out(model.norm_out(x, *params[0]))[0]

        if step == 1:
            torch.testing.assert_close(head(states[-1]), exact[0])
        history = self.history[branch]
        trials = {}
        for age, old in enumerate(reversed(history), 1):
            # A comparison is needed as a historical feature or a future label.
            if not ((age in GAPS and max(GAPS) < step <= self.steps-HORIZON)
                    or max(GAPS) < step-age <= self.steps-HORIZON):
                continue
            middle, absolute, relative, predictions = [], [], [], []
            for n in FRONTS:
                cached = old[-1] - old[n]
                predictions.append(head(states[n] + cached))
                if branch == "cond":
                    middle.append(mae(states[-1] - states[n], cached))
                    ref = old[n] - old[0]
                    diff = mae(states[n] - states[0], ref)
                    absolute.append(diff)
                    relative.append(diff / ref.float().abs().mean(-1).flatten().clamp_min(1e-8))
            metrics = {}
            if branch == "cond":
                metrics = dict(middle=torch.stack(middle), front_abs=torch.stack(absolute),
                               front_rel=torch.stack(relative))
            trials[age] = metrics, predictions
        history.append(states)
        self.pending[branch] = exact[0], trials
        if len(self.pending) == 2:
            self.flush(step)
            self.pending.clear()
            self.step = step
        return result

    def flush(self, step):
        def guided(c, u):
            return u.float() + self.scale * (c.float() - u.float())

        c, pc = self.pending["cond"]
        u, pu = self.pending["uncond"]
        dense = guided(c, u)
        current = {}
        for age, (metrics, positive) in pc.items():
            negative = pu[age][1]
            metrics["cfg"] = torch.stack([
                mae(guided(pos, neg), dense)
                for pos, neg in zip(positive, negative, strict=True)
            ])
            current[age] = metrics
        self.study.add(step, current)


def install():
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
        WanTransformer3DModel, get_forward_context,
    )

    original = WanTransformer3DModel.forward
    recorder = Recorder()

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

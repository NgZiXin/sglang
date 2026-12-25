"""Measure F0B0 residual reuse on a dense Wan trajectory."""
import functools
import os
from collections import deque
from pathlib import Path

import numpy as np
import torch

from intervals import DEFAULTS, Study


def mae(x, y):
    return (x.float() - y.float()).abs().mean(-1).flatten().cpu().numpy()


class Recorder:
    def __init__(self):
        self.path = Path(os.environ["INTERVAL_DIR"])
        self.scale = float(os.getenv("INTERVAL_CFG", "6"))
        thresholds = os.getenv("TOLERANCES", "").split()
        self.study = Study(int(os.getenv("INTERVAL_STEPS", "50")),
                           int(os.getenv("HORIZON", "10")),
                           list(map(float, thresholds)) or DEFAULTS)
        self.history = {b: deque(maxlen=self.study.horizon) for b in ("cond", "uncond")}
        self.pending = {}
        self.windows = {}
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
        states, params, exact, handles = {}, [], [], []

        def initial(module, args):
            x = args[0]
            if x.ndim == 4:
                x = x.squeeze(1)
            if x.ndim != 3 or x.shape[0] != 1:
                raise ValueError(f"Expected one video, got {x.shape}")
            states[0] = x.detach().clone()

        def final(module, args, out):
            states[-1] = out.detach().clone()

        def modulation(module, args):
            params.append(args[1:])

        def projected(module, args, out):
            exact.append(out[0].detach().clone())

        try:
            handles.append(model.blocks[0].register_forward_pre_hook(initial))
            handles.append(model.blocks[-1].register_forward_hook(final))
            handles.append(model.norm_out.register_forward_pre_hook(modulation))
            handles.append(model.proj_out.register_forward_hook(projected))
            result = run()
        finally:
            for handle in handles:
                handle.remove()

        if len(states) != 2 or len(params) != 1 or len(exact) != 1:
            raise RuntimeError("Missing dense Wan boundaries")

        def head(x):
            return model.proj_out(model.norm_out(x, *params[0]))[0]

        if step == 1:
            torch.testing.assert_close(head(states[-1]), exact[0])
        history = self.history[branch]
        candidates = [head(states[0] + old) for old in reversed(history)]
        history.append(states[-1] - states[0])
        self.pending[branch] = exact[0], candidates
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
        horizon = self.study.horizon
        for age, (pos, neg) in enumerate(zip(pc, pu, strict=True), 1):
            anchor = step - age
            if anchor + horizon > self.study.steps:
                continue
            window = self.windows.setdefault(anchor, [])
            window.append(mae(guided(pos, neg), dense))
            if age == horizon:
                self.study.add(anchor, np.stack(self.windows.pop(anchor)))
        if step == self.study.steps:
            self.study.finish(self.path / "analysis")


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

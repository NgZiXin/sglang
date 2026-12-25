"""Dense Wan2.1 token probes. One independent history per CFG branch."""
import functools
import os
from collections import deque
from pathlib import Path

import numpy as np
import torch

from analyze import OnlineAnalysis
from settings import FRONTS, CAPTURE_LAGS


def mae(x, y):
    return (x.float() - y.float()).abs().mean(-1).flatten()


def probe(old, new, head):
    # Boundaries are 0 (input), n (end of front), -1 (end of middle).
    for n in FRONTS:
        front = new[n] - new[0]
        ref = old[n] - old[0]
        diff = mae(front, ref)
        cached = old[-1] - old[n]
        middle = mae(new[-1] - new[n], cached)
        yield {
            "front_abs": diff,
            "front_rel": diff / ref.float().abs().mean(-1).flatten().clamp_min(1e-8),
            "middle_abs": middle,
            "middle_rel": middle / cached.float().abs().mean(-1).flatten().clamp_min(1e-8),
        }, head(new[n] + cached)


class Recorder:
    def __init__(self):
        self.path = Path(os.environ["DB_DIR"])
        self.back = int(os.environ["DB_BACK"])
        self.scale = float(os.environ["DB_CFG"])
        self.history = {b: deque(maxlen=max(CAPTURE_LAGS)) for b in ("cond", "uncond")}
        self.pending = {}
        self.step = 0
        self.save_npz = os.environ.get("DB_SAVE_NPZ", "0") == "1"
        self.analysis = OnlineAnalysis(self.path, self.back, int(os.getenv("DB_STEPS", "50")))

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
        end = len(model.blocks) - self.back
        if self.back < 0 or end <= max(FRONTS):
            raise ValueError("Invalid back depth or no middle blocks")

        states, suffix, params, exact, handles = {}, [], [], [], []

        def initial(module, args):
            x = args[0]
            if x.ndim == 4:
                x = x.squeeze(1)
            if x.ndim != 3 or x.shape[0] != 1:
                raise ValueError(f"Expected one video, got {x.shape}")
            states[0] = x.detach().clone()

        def boundary(key):
            def save(module, args, out):
                states[key] = out.detach().clone()
            return save

        def back_args(module, args, kwargs):
            suffix.append((module, args[1:], dict(kwargs)))

        def modulation(module, args):
            params.append(args[1:])

        def projected(module, args, out):
            exact.append(out[0].detach().clone())

        try:
            handles.append(model.blocks[0].register_forward_pre_hook(initial))
            for n in FRONTS:
                handles.append(model.blocks[n-1].register_forward_hook(boundary(n)))
            handles.append(model.blocks[end-1].register_forward_hook(boundary(-1)))
            for i in range(end, len(model.blocks)):
                handles.append(model.blocks[i].register_forward_pre_hook(
                    back_args, with_kwargs=True))
            handles.append(model.norm_out.register_forward_pre_hook(modulation))
            handles.append(model.proj_out.register_forward_hook(projected))
            result = run()
        finally:
            for handle in handles:
                handle.remove()

        if (len(states) != len(FRONTS) + 2 or len(suffix) != self.back
                or len(params) != 1 or len(exact) != 1):
            raise RuntimeError("Missing Wan boundaries. Disable caching and compilation.")

        def head(x):
            for block, args, kwargs in suffix:
                x = block(x, *args, **kwargs)
            return model.proj_out(model.norm_out(x, *params[0]))[0]

        if step == 1:
            torch.testing.assert_close(head(states[-1].clone()), exact[0])
        hist = self.history[branch]
        trials = {lag: list(probe(hist[-lag], states, head))
                  for lag in CAPTURE_LAGS if lag <= len(hist)}
        hist.append(states)
        self.pending[branch] = exact[0], trials
        if len(self.pending) == 2:
            self.flush(step)
            self.pending.clear()
            self.step = step
        return result

    def flush(self, step):
        def guide(c, u):
            return u.float() + self.scale * (c.float() - u.float())

        c, positive = self.pending["cond"]
        u, negative = self.pending["uncond"]
        dense = guide(c, u)
        current = {}
        for lag, items in positive.items():
            maps = []
            for (metrics, pc), (_, pu) in zip(items, negative[lag], strict=True):
                metrics["cfg_mae"] = mae(guide(pc, pu), dense)
                maps.append(metrics)
            data = {k: torch.stack([m[k] for m in maps]).cpu().numpy() for k in maps[0]}
            current[lag] = data
            if self.save_npz:
                with (self.path / f"step_{step:03}_lag_{lag}.npz").open("xb") as f:
                    np.savez(f, fronts=FRONTS, back=self.back, **data)
        self.analysis.add(step, current)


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

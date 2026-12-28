"""Dense Wan capture. No probe prediction enters the solver."""
from collections import deque
import functools
import os
from pathlib import Path

import numpy as np
import torch

STEPS = 50


def magnitude(x):
    return x.abs().mean(-1).flatten()


LAGS = (1, 2, 4, 8)


class Recorder:
    def __init__(self, folder, guidance=6.):
        self.folder = Path(folder)
        self.guidance = guidance
        self.step = 0
        self.pending = {}
        self.residuals = {b: deque(maxlen=max(LAGS)) for b in ("cond", "uncond")}
        self.velocities = deque(maxlen=max(LAGS))
        self.errors = {lag: deque(maxlen=lag) for lag in LAGS}
        self.rows = []

    @torch.no_grad()
    def record(self, model, ctx, run):
        batch = ctx.forward_batch
        if batch.is_warmup:
            return run()
        if batch.enable_teacache or batch.enable_spectrum:
            raise ValueError("Requires dense denoising")
        step = int(ctx.current_timestep)+1
        b = "uncond" if batch.is_cfg_negative else "cond"
        if b in self.pending or step != self.step+1 or step > STEPS:
            raise RuntimeError("Expected one pair of separate CFG calls per step")
        if not hasattr(self,"sigma"):
            sigmas = torch.as_tensor(batch.scheduler.sigmas).detach().float().flatten()[:STEPS]
            if len(sigmas)!=STEPS or not (sigmas.diff()<0).all():
                raise ValueError("Expected 50 decreasing sigmas")
            self.sigma = sigmas.clone()
        states, handles = {}, []
        def save(name, value):
            if name in states:
                raise RuntimeError("Duplicate boundary "+name)
            states[name] = value.detach().clone()

        def first(module, args, out):
            save("x", args[0])


        def params(module,args):
            states["params"] = args[1:]

        try:
            handles.append(model.blocks[0].norm1.register_forward_hook(first))
            handles.append(model.blocks[-1].register_forward_hook(lambda m,a,o: save("last",o)))
            handles.append(model.norm_out.register_forward_pre_hook(params))
            handles.append(model.proj_out.register_forward_hook(lambda m,a,o: save("exact",o[0])))
            result = run()
        finally:
            for h in handles:
                h.remove()
        x = states["x"]
        if x.ndim!=3 or x.shape[0]!=1 or x.shape!=states["last"].shape:
            raise RuntimeError("Expected one unsharded Wan video")
        def head(z):
            return model.proj_out(model.norm_out(z,*states["params"]))[0]
        if step==1:
            torch.testing.assert_close(head(states["last"]),states["exact"])
        if not hasattr(self,"grid"):
            _,_,frames,h,w = batch.latents.shape
            self.grid = (frames,h//2,w//2)
            if np.prod(self.grid) != x.shape[1]:
                raise ValueError("Unexpected token layout")
        # Only the scorer uses these extra projections. No change to the scheduler.
        history = self.residuals[b]
        cached = {lag: head(x + history[-lag]).float() for lag in LAGS if lag <= len(history)}
        history.append(states["last"] - x)
        self.pending[b] = (states["exact"].float(), cached)
        if len(self.pending) == 2:
            self.advance(step)
            self.pending.clear()
            self.step = step
            if step == STEPS:
                self.save()
        return result

    def guide(self, c, u):
        return u + self.guidance * (c - u)

    def advance(self, step):
        c, cached_c = self.pending["cond"]
        u, cached_u = self.pending["uncond"]
        fresh = self.guide(c, u)
        for lag in cached_c:
            anchor = self.velocities[-lag]
            stale = self.guide(cached_c[lag], cached_u[lag])
            # The score uses only the cached velocity and the current cheap head.
            score = magnitude(stale - anchor)
            truth = magnitude(fresh - stale)
            history = self.errors[lag]
            prior = history[0] if len(history) == lag else torch.full_like(truth, torch.nan)
            self.rows.append((step, lag, torch.stack(
                (score, truth, prior, magnitude(fresh - anchor))).cpu()))
            history.append(truth)
        self.velocities.append(fresh)

    def save(self):
        step, lag, values = zip(*self.rows)
        scores = torch.stack(values).numpy()
        if scores.shape != (sum(STEPS-k for k in LAGS), 4, int(np.prod(self.grid))):
            raise ValueError("Unexpected token count")
        expected = np.array(step) <= 2 * np.array(lag)
        if not (np.isfinite(scores[:, [0, 1, 3]]).all() and
                np.isfinite(scores[~expected, 2]).all() and np.isnan(scores[expected, 2]).all()):
            raise ValueError("Invalid cached-head measurement")
        tmp = self.folder / "measurements.partial.npz"
        np.savez_compressed(tmp, version=25, step=step, lag=lag, grid=self.grid,
                            sigmas=self.sigma.cpu().numpy(), guidance=self.guidance,
                            prompt=os.environ.get("PROMPT", ""), seed=int(os.getenv("SEED", "42")),
                            signal=scores[:, 0], truth=scores[:, 1], history=scores[:, 2],
                            fresh_change=scores[:, 3])
        tmp.replace(self.folder / "measurements.npz")


def install():
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformer3DModel, get_forward_context
    original = WanTransformer3DModel.forward
    rec = Recorder(os.environ["TOKEN_RUN"],float(os.environ["TOKEN_CFG"]))

    @functools.wraps(original)
    def wrapped(model,*args,**kwargs):
        return rec.record(model,get_forward_context(),lambda: original(model,*args,**kwargs))
    WanTransformer3DModel.forward = wrapped


if __name__ in ("__main__", "__mp_main__"):
    install()
if __name__ == "__main__":
    from sglang.cli.main import main
    main()

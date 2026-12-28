"""Dense Wan capture. No probe prediction enters the solver."""
import functools
import os
from pathlib import Path

import numpy as np
import torch

STEPS = 50


def magnitude(x):
    return x.abs().mean(-1).flatten()


def motion(now, last, previous_delta):
    """All differences use float32. A zero vector has no defined direction."""
    delta = now.float() - last.float()
    values = {"relative": magnitude(delta) / magnitude(last.float()).clamp_min(1e-8)}
    if previous_delta is not None:
        norm = delta.norm(dim=-1) * previous_delta.norm(dim=-1)
        cosine = (delta * previous_delta).sum(-1) / norm.clamp_min(1e-12)
        values["turn"] = (1 - cosine.clamp(-1, 1)).masked_fill(norm == 0, torch.nan).flatten()
        values["second"] = magnitude(delta - previous_delta)
    return delta, values


class Recorder:
    def __init__(self, folder, guidance=6.):
        self.folder = Path(folder)
        self.guidance = guidance
        self.step = 0
        self.pending = {}
        self.previous_residual = {}
        self.previous_input = {}
        self.previous_delta = {}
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
            if b == "cond":
                save("mod", out)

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
        if b == "cond":
            if states["mod"].shape != x.shape:
                raise RuntimeError("Modulation must preserve token layout")
            self.inputs = {"raw": x, "mod": states["mod"]}

        # Compare both branches under the current input and head.
        exact = states["exact"].float()
        error = None
        if step > 1:
            error = exact - head(x + self.previous_residual[b]).float()
        self.previous_residual[b] = states["last"] - x
        self.pending[b] = (exact, error)
        if len(self.pending) == 2:
            self.advance(step)
            self.pending.clear()
            self.step = step
            if step == STEPS:
                self.save()
        return result

    def guided(self, index):
        c, u = self.pending["cond"][index], self.pending["uncond"][index]
        return u + self.guidance * (c - u)

    def advance(self, step):
        v = self.guided(0)
        if step >= 2:
            change = magnitude(v - self.velocity)
            row = dict(velocity_change=change,
                       velocity_relative=change / magnitude(v).clamp_min(1e-8),
                       cfg_mae=magnitude(self.guided(1)))
            for key, x in self.inputs.items():
                delta, values = motion(x, self.previous_input[key], self.previous_delta.get(key))
                self.previous_delta[key] = delta
                row.update({key + "_" + k: val for k, val in values.items()})
            if step >= 3:
                for target in ("velocity_change", "velocity_relative", "cfg_mae"):
                    row["previous_" + target] = self.previous_row[target]
                self.rows.append({k: val.cpu().numpy() for k, val in row.items()})
            self.previous_row = row
        self.previous_input = self.inputs
        self.velocity = v

    def save(self):
        arrays = {key: np.stack([r[key] for r in self.rows]) for key in self.rows[0]}
        for key, x in arrays.items():
            if x.shape != (STEPS - 2, int(np.prod(self.grid))):
                raise ValueError("Unexpected token shape for " + key)
            if np.isinf(x).any() or (np.isnan(x).any() and not key.endswith("_turn")):
                raise ValueError("Nonfinite " + key)
        tmp = self.folder / "measurements.partial.npz"
        np.savez_compressed(tmp, version=24, step=np.arange(3, STEPS + 1),
                            grid=self.grid, sigmas=self.sigma.cpu().numpy(),
                            prompt=os.environ.get("PROMPT", ""), seed=int(os.getenv("SEED", "42")),
                            guidance=self.guidance, **arrays)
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

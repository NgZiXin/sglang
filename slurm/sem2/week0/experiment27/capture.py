"""Read-only Wan probes. Extra stale head evaluations never enter the scheduler."""
import functools
import os
from pathlib import Path

import numpy as np
import torch

STEPS = 50


class Recorder:
    def __init__(self, folder, guidance=6.):
        self.folder = Path(folder)
        self.guidance = guidance
        self.pending = {}
        self.history = {"cond": [], "uncond": []}
        self.velocities = []
        self.step = 0
        self.errors = []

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
            self.sigma = sigmas.cpu().numpy()
        states, handles = {}, []
        def save(name, value):
            if name in states:
                raise RuntimeError("Duplicate boundary "+name)
            states[name] = value.detach().clone()

        def first(module, args):
            save("x",args[0])

        def params(module,args):
            states["params"] = args[1:]

        try:
            handles.append(model.blocks[0].register_forward_pre_hook(first))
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
        # Apply the same current output head to each separate old residual.
        # No results of these probes are fed back to the solver.
        exact = states["exact"].float()
        errors = [exact - head(x + residual).float() for residual in self.history[b]]
        self.pending[b] = (exact, errors)
        self.history[b].append(states["last"] - x)
        if len(self.pending) == 2:
            c, cond_errors = self.pending["cond"]
            u, uncond_errors = self.pending["uncond"]
            # Guide signed vectors before reducing across output channels.
            self.velocities.append(self.guided_mae(c, u).cpu())
            if step > 1:
                self.errors.append(torch.stack([
                    self.guided_mae(dc, du)
                    for dc, du in zip(cond_errors, uncond_errors, strict=True)
                ]).cpu())
            self.pending.clear()
            self.step = step
            if step == STEPS:
                self.history.clear()
                self.save()
        return result

    def guided_mae(self, cond, uncond):
        return (uncond + self.guidance * (cond - uncond)).abs().mean(-1)[0]

    def save(self):
        current, anchor = np.tril_indices(STEPS, k=-1)
        arrays = dict(cfg_mae=torch.cat(self.errors).numpy(),
                      velocity_l1=torch.stack(self.velocities).numpy())
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise RuntimeError("Nonfinite measurement")
        temp = self.folder / "measurements.partial.npz"
        np.savez_compressed(temp, version=27, anchor=anchor+1, step=current+1,
                            sigmas=self.sigma, grid=self.grid, guidance=self.guidance,
                            prompt=os.environ.get("PROMPT", ""), seed=int(os.getenv("SEED", "42")),
                            **arrays)
        temp.replace(self.folder / "measurements.npz")
        self.errors.clear()
        self.velocities.clear()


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

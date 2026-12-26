"""Read-only Wan probes. Extra stale head evaluations never enter the scheduler."""
import functools
import os
from pathlib import Path

import torch

from study import STEPS, TAIL, TOLS, validate, write


def relative(current, old):
    ref = old.float()
    return (current.float()-ref).abs().mean()/ref.abs().mean().clamp_min(1e-8)


class Recorder:
    def __init__(self, folder, guidance=6.):
        self.folder = Path(folder)
        self.guidance = guidance
        self.pending = {}
        self.history = {}
        self.previous_error = None
        self.step = 0
        self.ids, self.values = [], []
        self.drift = None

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
            self.sigma = [None] + sigmas.tolist()
        states, handles = {}, []
        def save(name, value):
            if name in states:
                raise RuntimeError("Duplicate boundary "+name)
            states[name] = value.detach().clone()

        def first(module, args, out):
            save("x",args[0])
            if b=="cond":
                save("mod",out)

        def params(module,args):
            states["params"] = args[1:]

        try:
            handles.append(model.blocks[0].norm1.register_forward_hook(first))
            if b=="cond":
                handles.append(model.blocks[3].register_forward_hook(lambda m,a,o: save("h4",o)))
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
        if b=="cond":
            f4 = states["h4"]-x
            if step>1:
                self.drift = torch.stack((relative(x,self.raw),relative(states["mod"],self.mod),
                                          relative(f4,self.f4)))
            self.raw, self.mod, self.f4 = x, states["mod"], f4
        change = None
        if 2<=step<=STEPS-TAIL:
            stale = head(x+self.history[b])
            change = states["exact"].float()-stale.float()
        self.history[b] = states["last"]-x
        self.pending[b] = change
        if len(self.pending)==2:
            self.flush(step)
            self.pending.clear()
            self.step = step
        return result

    def flush(self,t):
        if 2<=t<=STEPS-TAIL:
            cond,neg = self.pending["cond"],self.pending["uncond"]
            error = (neg+self.guidance*(cond-neg)).abs().mean(-1).flatten()
            if t>=3:
                gap = self.sigma[t-1]-self.sigma[t]
                history = self.previous_error*(gap/(self.sigma[t-2]-self.sigma[t-1]))
                for tol in TOLS:
                    mask = error>tol
                    self.ids.append((t,tol,gap))
                    self.values.append(torch.stack((*self.drift,history.mean(),
                        (history>tol).float().mean(),error.mean(),mask.float().mean())))
            self.previous_error = error
        if t==STEPS:
            data = torch.stack(self.values).cpu().tolist()
            names = ("step","tolerance","sigma_step","raw","mod","f4",
                     "hist_mean","hist_fraction","error_mae","oracle")
            rows = [dict(zip(names,(*key,*values),strict=True))
                    for key,values in zip(self.ids,data,strict=True)]
            validate(rows)
            write(self.folder/"budgets.csv",rows)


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

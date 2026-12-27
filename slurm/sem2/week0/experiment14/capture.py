"""Read-only Wan probes. Extra stale head evaluations never enter the scheduler."""
from collections import deque
import functools
import os
from pathlib import Path

import numpy as np
import torch

STEPS = 50


GAPS = (1, 2, 4, 6, 8)
THRESHOLD = .158489


def guided_error(c, u, guidance):
    return (u + guidance*(c-u)).abs().mean(-1)[0]


def probe(head, x, exact, anchor, factor):
    # anchor = input and final state at last refresh, residual one refresh earlier.
    xa, ha, rp = anchor
    ra = ha-xa
    delta = ((ra.float()-rp.float())*factor.reshape(1,-1,1)).to(ra.dtype)
    stale = head(x+ra).float()
    truth = exact.float()-stale
    # Only change the head in the previous measurement. Scale after projection.
    head_only = head(ha).float()-head(xa+rp).float()
    base = xa+ra
    b = head(base+delta).float()-head(base).float()
    c = head((x+ra)+delta).float()-stale
    return truth, head_only, b, c


class Recorder:
    def __init__(self, folder, guidance=6.):
        self.folder = Path(folder)
        self.guidance = guidance
        self.pending = {}
        self.history = deque(maxlen=max(GAPS))
        self.step = 0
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
        if any(v.ndim != 3 or v.shape[1] != 1 for v in states["params"]):
            raise ValueError("Expected per-video output modulation")
        self.pending[b] = (x, states["last"], states["exact"], head)
        if len(self.pending)==2:
            self.advance(step)
            self.pending.clear()
            self.step = step
            if step==STEPS:
                self.history.clear()
                self.save()
        return result

    def advance(self, t):
        # 1-based steps. Only the two non-adaptive tail steps have no probes.
        if t>STEPS-2:
            return
        current = {b:(x,h) for b,(x,h,_,_) in self.pending.items()}
        if t==1:
            self.sigma = self.sigma.to(current["cond"][0].device)
            self.prev = {b:h-x for b,(x,h) in current.items()}
            return
        snapshots = {b:(x,h,self.prev[b]) for b,(x,h) in current.items()}
        self.prev = {b:h-x for b,(x,h) in current.items()}
        s = self.sigma
        if t==2:
            diffs = {}
            for b,(x,_,exact,head) in self.pending.items():
                diffs[b] = exact.float()-head(x+snapshots[b][2]).float()
            last_error = guided_error(diffs["cond"],diffs["uncond"],self.guidance)
            self.last = torch.full_like(last_error,2,dtype=torch.long)
            self.previous = self.last-1
            self.anchor = snapshots.copy()
            self.error = last_error
        else:
            for gap in GAPS:
                if gap > len(self.history):
                    continue
                a = t-gap
                factor = (s[a-1]-s[t-1])/(s[a-2]-s[a-1])
                anchor, error = self.history[-gap]
                truth, _ = self.compare(t,gap,anchor,error,factor)
                if gap==1:
                    last_error = truth
            factor = (s[self.last-1]-s[t-1])/(s[self.previous-1]-s[self.last-1])
            truth, score = self.compare(t,0,self.anchor,self.error,factor)
            active = score>THRESHOLD
            ids = active.nonzero().flatten()
            if ids.numel()==1:
                active[(ids+1)%active.numel()] = True
            self.previous = torch.where(active,self.last,self.previous)
            self.last = torch.where(active,t,self.last)
            self.error = torch.where(active,truth,self.error)
            for b,(x,h) in current.items():
                xa,ha,rp = self.anchor[b]
                new = (x,h,ha-xa)
                self.anchor[b] = tuple(torch.where(active[None,:,None],n,o)
                                       for n,o in zip(new,(xa,ha,rp)))
        self.history.append((snapshots,last_error))

    def compare(self,t,gap,anchor,error,factor):
        diff = {b:probe(head,x,exact,anchor[b],factor)
                for b,(x,_,exact,head) in self.pending.items()}
        truth, head_only, b, c = [guided_error(pos,neg,self.guidance)
                                  for pos,neg in zip(diff["cond"],diff["uncond"])]
        a = error*factor
        scores = torch.stack((truth,a,head_only*factor,b,c))
        # Async history can be reconstructed from A and the threshold.
        self.rows.append((t,gap,scores.cpu()))
        return truth,a

    def save(self):
        steps,gaps,data = zip(*self.rows)
        values = torch.stack(data).numpy()
        if not np.isfinite(values).all():
            raise RuntimeError("Nonfinite measurement")
        temp = self.folder/"measurements.partial.npz"
        np.savez_compressed(temp,version=14,step=steps,gap=gaps,threshold=THRESHOLD,
                            sigmas=self.sigma.cpu().numpy(),grid=self.grid,guidance=self.guidance,
                            prompt=os.environ.get("PROMPT",""),seed=int(os.getenv("SEED","42")),
                            **dict(zip(("truth","A","head_only","B","C"),values.transpose(1,0,2))))
        temp.replace(self.folder/"measurements.npz")
        self.rows.clear()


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

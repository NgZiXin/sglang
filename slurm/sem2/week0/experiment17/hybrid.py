"""F4 controls counts. Historical guided middle-reuse error selects positions."""
from contextlib import contextmanager
from pathlib import Path
import sys
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiment5"))
from f4_cache import F4Cache, FRONT, distance


def groups(grid, region, device):
    t,h,w = grid
    a,b,c = region
    if t%a or h%b or w%c:
        raise ValueError("Region must divide the Wan token grid")
    return (torch.arange(t*h*w,device=device).reshape(t//a,a,h//b,b,w//c,c)
            .permute(0,2,4,1,3,5).reshape(-1,a*b*c))


def redistribute(mask, score, group):
    counts = mask[group].sum(1,keepdim=True)
    order = score[group].argsort(dim=1,descending=True,stable=True)
    positions = group.gather(1,order)
    rank = torch.arange(group.shape[1],device=group.device)
    return torch.zeros_like(mask).scatter_(0,positions.flatten(),(rank<counts).flatten())


class HybridCache(F4Cache):
    def __init__(self, mode, steps, threshold, grid, sigmas, warmup=2, tail=2):
        super().__init__("f4_relative",steps,threshold,warmup=warmup,tail=tail)
        self.max_age = None
        self.grid = tuple(grid)
        self.region = {"token_f4":(1,1,1),"global_cfg":self.grid,
                       "region_cfg":(3,5,4)}[mode]
        self.hybrid = mode!="token_f4"
        if warmup<2:
            raise ValueError("Need two full observations")
        self.sigma = torch.as_tensor(sigmas).detach().float().flatten()[:steps]
        if len(self.sigma)!=steps or not (self.sigma.diff()<0).all():
            raise ValueError("Invalid sigma schedule")
        self.probing = False
        self.probe = None

    def select(self, front):
        if self.t==0:
            super().select(front)
            self.group = groups(self.grid,self.region,front.device)
            if self.group.numel()!=self.n:
                raise ValueError("Invalid token layout")
            self.sigma = self.sigma.to(front.device)
            self.rate = torch.zeros(self.n,device=front.device)
            return
        if self.t>=self.steps or front.shape[1]!=self.n:
            raise ValueError("Unexpected step or grid")
        self.elapsed = self.sigma[self.last]-self.sigma[self.t]
        forced = self.t<self.warmup or self.t>=self.steps-self.tail
        self.ids = None
        if not forced:
            mask = distance("f4_relative",front,self.ref)>self.threshold
            if self.hybrid:
                mask = redistribute(mask,self.rate*self.elapsed,self.group)
            ids = mask.nonzero().flatten()
            if len(ids)<self.n:
                self.ids = ids
        self.active = self.n if self.ids is None else len(self.ids)
        self.work = self.ids.repeat(2) if self.active==1 else self.ids
        self.rows.append(dict(step=self.t+1,active=self.active,tokens=self.n,
                              fraction=self.active/self.n,forced=int(forced),
                              padding=int(self.active==1)))
        if self.ids is None:
            self.ref.copy_(front)
        elif self.active:
            self.ref.index_copy_(1,self.ids,self.take(front))

    def take(self,x):
        return x if self.ids is None else x.index_select(1,self.ids)

    def merge(self,x):
        # Save before F4Cache overwrites the old middle residual.
        if self.hybrid and self.t and self.active:
            self.probe = self.take(self.base)+self.take(self.middle[self.branch])
        return super().merge(x)

    def norm_args(self,module,args):
        if not self.probing:
            self.params = args[1:]

    def projected(self,module,args,result):
        if self.probing or self.probe is None:
            return
        self.probing = True
        try:
            stale = module(self.model.norm_out(self.probe,*self.params))[0]
        finally:
            self.probing = False
            self.probe = None
        change = self.take(result[0]).float()-stale.float()
        if self.branch=="cond":
            self.positive = change
        else:
            error = (change+6.*(self.positive-change)).abs().mean(-1)[0]
            self.positive = None
            if self.ids is None:
                self.rate.copy_(error/self.elapsed)
            else:
                self.rate.index_copy_(0,self.ids,error/self.elapsed[self.ids])

    @contextmanager
    def install(self,model,branch):
        self.model = model
        hooks = []
        try:
            if self.hybrid:
                hooks.append(model.norm_out.register_forward_pre_hook(self.norm_args))
                hooks.append(model.proj_out.register_forward_hook(self.projected))
            with super().install(model,branch):
                yield
            if not torch.isfinite(self.rate).all():
                raise RuntimeError("Nonfinite historical rates")
        finally:
            for hook in hooks:
                hook.remove()
            self.model = self.probe = self.positive = None

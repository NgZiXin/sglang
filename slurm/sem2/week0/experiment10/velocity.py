"""HSA Eq. 7 as a dynamic refresh signal, retaining Wan residual/KV reuse."""
from pathlib import Path
import sys

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiment4"))
from token_cache import TokenCache

VELOCITY = ("abs_step", "abs_sigma", "rel_step", "rel_sigma")


def velocity_change(now, previous):
    delta = (now-previous).abs().mean(-1)[0]
    return delta, delta / now.abs().mean(-1)[0].clamp_min(1e-8)


class VelocityCache(TokenCache):
    def __init__(self, mode, *args, **kwargs):
        if mode not in ("cfg_sigma", "probe", *VELOCITY):
            raise ValueError(mode)
        # Use the projection probe only for historical CFG and the dense diagnostic.
        super().__init__("fixed" if mode in VELOCITY else "cfg_sigma", *args, **kwargs)
        self.policy = mode
        self.max_age = None
        self.previous = None
        self.outputs, self.ages, self.samples = {}, [], []

    def select(self, x):
        if self.t == 0:
            return super().select(x)  # initialize buffers on the first forced step
        if x.shape[1] != self.n or self.t >= self.steps:
            raise RuntimeError("Unexpected step or token count")
        if self.policy.endswith("_step"):
            self.elapsed = (self.t-self.last).float()
        else:
            self.elapsed = self.sigma[self.last]-self.sigma[self.t]
        forced = self.policy == "probe" or self.t < self.warmup or self.t >= self.steps-self.tail
        self.ids = None
        promoted = False
        if not forced:
            ids = (self.rate*self.elapsed > self.threshold).nonzero().flatten()
            if ids.numel() == 1:
                ids = torch.cat((ids, (ids+1) % self.n)).sort().values
                promoted = True
            if ids.numel() < self.n:
                self.ids = ids
        self.active = self.n if self.ids is None else self.ids.numel()
        self.rows.append(dict(step=self.t+1, active=self.active, tokens=self.n,
                              fraction=self.active/self.n, forced=int(forced),
                              promoted=int(promoted)))

    def projected(self, module, args, result):
        if not self.probing and self.policy != "cfg_sigma" and self.active:
            self.outputs[self.branch] = self.take(result[0]).float()
        super().projected(module, args, result)

    def guided(self, values):
        negative = values["uncond"]
        return negative + self.guidance*(values["cond"]-negative)

    def commit(self):
        if self.outputs:
            now = self.guided(self.outputs)
            if self.previous is None:
                self.previous = now
            else:
                absolute, relative = velocity_change(now, self.take(self.previous))
                if self.policy == "probe":
                    error = self.guided(self.pending).abs().mean(-1)[0]
                    self.samples.append(torch.stack((error, absolute, relative)))
                else:
                    score = relative if self.policy.startswith("rel_") else absolute
                    if self.ids is None:
                        self.rate.copy_(score/self.elapsed)
                    else:
                        self.rate.index_copy_(0, self.ids, score/self.elapsed.index_select(0,self.ids))
                if self.ids is None:
                    self.previous = now
                else:
                    self.previous.index_copy_(1,self.ids,now)
            self.outputs.clear()
        super().commit()
        self.ages.append((self.t-1-self.last).to(torch.int16))

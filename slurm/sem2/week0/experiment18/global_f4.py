"""One video-wide DB Cache residual score, historical CFG token ranking."""
import math
from pathlib import Path
import sys

import torch
from budget import refresh_fraction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment17"))
from hybrid import HybridCache, FRONT


class GlobalF4Cache(HybridCache):
    def __init__(self, steps, alpha, **kwargs):
        refresh_fraction(0.,alpha)
        super().__init__("global_cfg", steps, 0., **kwargs)
        self.alpha = alpha

    def select(self, front):
        if self.t == 0:
            super().select(front)
            self.rows[-1].update(global_f4=None,
                                 requested_fraction=1., reason="warmup")
            return
        if self.t >= self.steps or front.shape[1] != self.n:
            raise ValueError("Unexpected step or grid")
        # Middle residuals and KV entries have individual refresh histories.
        self.elapsed = self.sigma[self.last] - self.sigma[self.t]
        forced = self.t < self.warmup or self.t >= self.steps-self.tail
        # Aggregate the drift against each token's last middle-stack refresh.
        score = float((front.float()-self.ref.float()).abs().mean() /
                      self.ref.float().abs().mean().clamp_min(1e-8))
        fraction = 1. if forced else refresh_fraction(score, self.alpha)
        self.active = round(self.n*fraction)
        self.ids = None
        if self.active == self.n:
            self.ref.copy_(front)
            reason = ("warmup" if self.t < self.warmup else "tail") if forced else "full"
        else:
            rank = self.rate*self.elapsed
            self.ids = rank.topk(self.active,sorted=False).indices.sort().values
            if self.active:
                self.ref.index_copy_(1,self.ids,front.index_select(1,self.ids))
            reason = "partial" if self.active else "reuse"
        # Experiment 5's middle stack pads a single query, discarding its duplicate.
        self.work = self.ids.repeat(2) if self.active==1 else self.ids
        self.rows.append(dict(step=self.t+1, active=self.active, tokens=self.n,
                              fraction=self.active/self.n, forced=int(forced),
                              padding=int(self.active==1),
                              global_f4=score, requested_fraction=fraction, reason=reason))

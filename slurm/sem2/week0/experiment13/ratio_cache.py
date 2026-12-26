"""Frozen global budget and historical CFG ranking on Experiment 4's sparse path."""
import json
from pathlib import Path
import sys

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiment4"))
from token_cache import TokenCache


class RatioCache(TokenCache):
    def __init__(self, mode, sigmas, steps):
        if mode not in ("A", "B"):
            raise ValueError(mode)
        params = json.loads(Path(__file__).with_name("coefficients.json").read_text())
        super().__init__("cfg_sigma", sigmas, steps, params["tolerance"],
                         warmup=2, tail=2, guidance=6.)
        self.max_age = None
        self.weights = params[mode]

    def select(self, x):
        if self.t == 0:
            super().select(x)
            self.rows[-1].update(hist_fraction=None, delta_sigma=None, mean_age=None,
                                 raw_ratio=None, predicted_ratio=None)
            return
        if self.t >= self.steps or x.shape[1] != self.n:
            raise ValueError("Unexpected step or grid")
        self.age = self.t - self.last
        self.elapsed = self.sigma[self.last] - self.sigma[self.t]
        forced = self.t < self.warmup or self.t >= self.steps-self.tail
        h = gap = age = raw = ratio = None
        count = self.n
        self.ids = None
        promoted = False
        if not forced:
            score = self.rate * self.elapsed
            h, gap, age = torch.stack(((score > self.threshold).float().mean(),
                                       self.sigma[self.t-1] - self.sigma[self.t],
                                       self.age.float().mean())).tolist()
            w = self.weights
            raw = (w["intercept"] + w["hist_fraction"]*h + w["delta_sigma"]*gap
                   + w["mean_age"]*age)
            ratio = min(max(raw, 0.), 1.)
            count = round(ratio*self.n)
            if count == 1:  # Wan squeezes the singleton query dimension.
                count = 2
                promoted = True
            if count < self.n:
                self.ids = score.topk(count, sorted=False).indices.sort().values
        self.active = count
        self.rows.append(dict(step=self.t+1, active=count, tokens=self.n,
                              fraction=count/self.n, forced=int(forced), promoted=int(promoted),
                              hist_fraction=h, delta_sigma=gap, mean_age=age,
                              raw_ratio=raw, predicted_ratio=ratio))

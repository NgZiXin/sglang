"""Wan timestep change allocates queries. Historical CFG selects them."""
import csv
import math
from pathlib import Path
import sys

import torch

from policy import POLICIES, WARMUP

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiment4"))
from token_cache import TokenCache


class TimeCache(TokenCache):
    def __init__(self, sigmas, timesteps, mode="raw_e"):
        column, self.alpha = POLICIES[mode]
        super().__init__("cfg_sigma", sigmas, 50, threshold=0., warmup=WARMUP, tail=2, guidance=6.)
        self.max_age = None
        with Path(__file__).with_name("schedule.txt").open() as f:
            schedule = list(csv.DictReader(f))
        grid = torch.as_tensor(timesteps).flatten().tolist()
        if (grid != [int(r["timestep"]) for r in schedule]
                or [int(r["step"]) for r in schedule] != list(range(1, 51))):
            raise ValueError("Schedule requires the original 50-step Wan grid with shift 8")
        self.delta = [None] + [float(r[column]) for r in schedule[1:]]
        if not all(math.isfinite(v) and v >= 0 for v in self.delta[WARMUP:-2]):
            raise ValueError("Invalid timestep embedding drift")

    def select(self, x):
        if self.t == 0:
            super().select(x)
            self.rows[-1].update(allocation_signal=None, ratio=1.)
            return
        if self.t >= self.steps or x.shape[1] != self.n:
            raise ValueError("Unexpected step or token grid")
        self.age = self.t - self.last
        self.elapsed = self.sigma[self.last] - self.sigma[self.t]
        forced = self.t < self.warmup or self.t >= self.steps - self.tail
        ratio = 1. if forced else min(1., self.alpha * self.delta[self.t])
        count = round(self.n * ratio)
        promoted = count == 1
        if promoted:
            count = 2  # Wan squeezes singleton query dimensions.
        self.ids = None
        if count < self.n:
            scores = self.rate * self.elapsed
            self.ids = scores.topk(count, sorted=False).indices.sort().values
        self.active = count
        self.rows.append(dict(step=self.t+1, active=count, tokens=self.n,
                              fraction=count/self.n, forced=int(forced), promoted=int(promoted),
                              allocation_signal=self.delta[self.t], ratio=ratio))

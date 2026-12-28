"""Wan timestep change allocates queries. Compare historical CFG and dynamic sigma."""
import csv
import math
from pathlib import Path
import sys

import torch

from policy import POLICIES, WARMUP

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiment4"))
from token_cache import TokenCache


class TimeCache(TokenCache):
    def __init__(self, sigmas, timesteps, mode):
        column, self.alpha = POLICIES[mode]
        super().__init__("cfg_sigma" if mode == "historical_cfg" else "fixed", sigmas, 50, threshold=0., warmup=WARMUP, tail=2, guidance=6.)
        self.max_age = None
        self.selection = mode
        self.priorities = []
        self.outputs = {}
        self.previous = None
        self.selected = []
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
            self.selected.append(None)
            self.priorities.append(None)
            self.rows[-1].update(allocation_signal=None, ratio=1.)
            return
        if self.t >= self.steps or x.shape[1] != self.n:
            raise ValueError("Unexpected step or token grid")
        forced = self.t < self.warmup or self.t >= self.steps - self.tail
        ratio = 1. if forced else min(1., self.alpha * self.delta[self.t])
        count = round(self.n * ratio)
        promoted = count == 1
        if promoted:
            count = 2  # Wan squeezes singleton query dimensions.
        self.ids = None
        self.elapsed = self.sigma[self.last] - self.sigma[self.t]
        priority = None
        if count < self.n:
            priority = self.rate * self.elapsed
            selected = priority.topk(count, sorted=False).indices
            self.ids = selected.sort().values
        # Capture the exact pre-decision scores before commit updates the rates.
        self.priorities.append(priority.clone() if priority is not None else None)
        self.selected.append(self.ids)
        self.active = count
        self.rows.append(dict(step=self.t+1, active=count, tokens=self.n,
                              fraction=count/self.n, forced=int(forced), promoted=int(promoted),
                              allocation_signal=self.delta[self.t], ratio=ratio))

    def masks(self):
        """Build the actual masks after denoising to avoid per-step CPU transfers."""
        if len(self.selected) != self.steps:
            raise RuntimeError("Incomplete selection history")
        masks = torch.ones((self.steps, self.n), device=self.last.device, dtype=torch.bool)
        for row, ids in zip(masks, self.selected):
            if ids is not None:
                row.zero_().index_fill_(0, ids, True)
        return masks.cpu().numpy()

    def priority_maps(self):
        empty = torch.zeros_like(self.rate)
        return torch.stack([p if p is not None else empty for p in self.priorities])

    def projected(self, module, args, result):
        if self.selection == "dynamic_sigma":
            self.outputs[self.branch] = self.take(result[0]).float()
        # For historical CFG, TokenCache computes the stale-head probe here.
        super().projected(module, args, result)

    def commit(self):
        if self.selection == "dynamic_sigma":
            u = self.outputs["uncond"]
            now = u + self.guidance * (self.outputs["cond"] - u)
            self.outputs.clear()
            if self.previous is not None:
                diff = (now - self.take(self.previous)).abs().sum(-1)[0]
                change = diff / now.abs().sum(-1)[0].clamp_min(1e-8)
                if self.ids is None:
                    self.rate.copy_(change / self.elapsed)
                else:
                    self.rate.index_copy_(0, self.ids, change / self.elapsed.index_select(0, self.ids))
            if self.ids is None:
                self.previous = now
            else:
                self.previous.index_copy_(1, self.ids, now)
        super().commit()

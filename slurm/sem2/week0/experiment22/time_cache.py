"""Wan timestep change allocates queries. Rank by frozen or dynamic velocity change."""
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
        super().__init__("fixed", sigmas, 50, threshold=0., warmup=WARMUP, tail=2, guidance=6.)
        self.max_age = None
        self.selection = mode if mode.startswith("dynamic_") else (
            "frozen_sigma" if mode == "raw_e_sigma" else "frozen")
        self.dynamic = self.selection.startswith("dynamic_")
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
        priority = None
        if count < self.n:
            priority = self.rate
            if self.selection.endswith("_sigma"):
                priority = self.rate * (self.sigma[self.last] - self.sigma[self.t])
            if self.selection == "frozen":
                selected = self.order[:count]
            else:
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
        if self.dynamic or self.t < self.warmup:
            velocity = result[0]
            if self.selection == "dynamic_sigma":
                velocity = self.take(velocity)
            self.outputs[self.branch] = velocity.float()
        super().projected(module, args, result)

    def commit(self):
        if self.outputs:
            u = self.outputs["uncond"]
            now = u + self.guidance * (self.outputs["cond"] - u)
            self.outputs.clear()
            fresh_only = self.selection == "dynamic_sigma"
            if self.previous is not None:
                prev = self.take(self.previous) if fresh_only else self.previous
                change = (now - prev).abs().sum(-1)[0] / now.abs().sum(-1)[0].clamp_min(1e-8)
                if fresh_only:
                    # TokenCache.commit updates last only after this measurement.
                    last = self.last if self.ids is None else self.last.index_select(0, self.ids)
                    rate = change / (self.sigma[last] - self.sigma[self.t])
                    if self.ids is None:
                        self.rate.copy_(rate)
                    else:
                        self.rate.index_copy_(0, self.ids, rate)
                elif self.dynamic:
                    self.rate.copy_(change)
                else:
                    self.rate.add_(change)
            if fresh_only and self.ids is not None:
                self.previous.index_copy_(1, self.ids, now)
            else:
                self.previous = now
            if not self.dynamic and self.t == self.warmup - 1:
                self.rate.div_(self.warmup - 1)
                self.order = torch.argsort(self.rate, descending=True, stable=True)
                self.previous = None
        super().commit()

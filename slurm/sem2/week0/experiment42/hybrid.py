"""Global Wan e0 scheduling and per-token historical CFG residual updates."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment4"))
from token_cache import TokenCache


class Gate:
    low, high = 0.04, 0.08

    def __init__(self):
        self.local = self.global_sum = 0.

    def advance(self, step, delta):
        if not math.isfinite(delta):
            raise ValueError("Nonfinite TeaCache signal")
        a, b = self.local + delta, self.global_sum + delta
        if step <= 5 or b >= self.high:
            decision = "full"
        elif a >= self.low:
            decision = "partial"
        else:
            decision = "reuse"
        self.local = a if decision == "reuse" else 0.
        self.global_sum = 0. if decision == "full" else b
        return dict(decision=decision, increment=delta, since_compute=a, since_full=b)


class Hybrid(TokenCache):
    def __init__(self, sigmas, coefficients):
        super().__init__("cfg_sigma", sigmas, 50, threshold=0.10, warmup=5,
                         tail=0, max_age=50, guidance=6.)
        self.gate = Gate()
        self.poly = np.poly1d(coefficients)
        self.prev = None
        self.observed = -1

    def observe(self, e0):
        # e0 is identical for the two CFG branches. Advance once per solver step.
        if self.pending:
            return
        if self.observed != self.t-1:
            raise RuntimeError("Duplicate timestep")
        delta = 0.
        if self.t >= self.warmup:
            raw = ((e0-self.prev).abs().mean()/self.prev.abs().mean()).item()
            delta = float(self.poly(raw))
        self.prev = e0.detach().clone()
        self.observed = self.t
        self.event = self.gate.advance(self.t+1, delta)

    def select(self, x):
        if self.observed != self.t:
            raise RuntimeError("Missing e0")
        action = self.event["decision"]
        if self.t < self.warmup or action == "partial":
            # Parent handles warmup, sparse selection and Wan singleton promotion.
            super().select(x)
        else:
            if x.shape[1] != self.n:
                raise RuntimeError("Token grid changed")
            self.elapsed = self.sigma[self.last] - self.sigma[self.t]
            self.ids = None if action == "full" else self.last[:0]
            self.active = self.n if self.ids is None else 0
            self.rows.append(dict(step=self.t+1, active=self.active, tokens=self.n,
                                  fraction=self.active/self.n, forced=0, promoted=0))
        self.rows[-1].update(self.event)

    def attention(self, module, args):
        if self.event["decision"] == "full":
            return super().attention(module, args)
        if self.event["decision"] != "partial" or not self.active:
            raise RuntimeError("Unexpected attention on reuse")
        if self.ids is None:
            return  # All selected. Use current QKV without persisting it.
        q, k, v = args
        ck, cv = self.kv[module, self.branch]
        # Out-of-place updates preserve the last full KV for both CFG branches.
        return q, ck.index_copy(1, self.ids, k), cv.index_copy(1, self.ids, v)

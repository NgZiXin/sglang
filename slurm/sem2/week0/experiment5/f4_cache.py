"""Request-local F4B0 cache for eager Wan. All positions reach block four."""
import math
from contextlib import contextmanager

import torch


FRONT = 4
MODES = ("global_relative", "f4_absolute", "f4_relative")


def distance(mode, current, reference):
    """Compare conditional front residuals to their last actual refresh."""
    delta = (current.float() - reference.float()).abs()
    if mode == "global_relative":
        return delta.mean() / reference.float().abs().mean().clamp_min(1e-8)
    value = delta.mean(-1)[0]
    if mode == "f4_absolute":
        return value
    if mode == "f4_relative":
        return value / reference.float().abs().mean(-1)[0].clamp_min(1e-8)
    raise ValueError(mode)


class F4Cache:
    def __init__(self, mode, steps, threshold, max_age=10, warmup=2, tail=2):
        if mode not in MODES or not math.isfinite(threshold) or threshold < 0:
            raise ValueError("Invalid mode or threshold")
        if not (1 <= warmup <= steps and 0 <= tail <= steps-warmup and max_age >= 1):
            raise ValueError("Invalid warmup, tail or maximum age")
        self.mode, self.steps, self.threshold = mode, steps, threshold
        self.max_age, self.warmup, self.tail = max_age, warmup, tail
        self.global_only = mode == "global_relative"
        self.t = 0
        self.next_branch = "cond"
        self.kv, self.middle, self.rows = {}, {}, []

    def select(self, front):
        n = front.shape[1]
        if self.t == 0:
            if n < 2:
                raise ValueError("Expected at least two positions")
            self.n = n
            self.last = torch.full((n,), -1, dtype=torch.long, device=front.device)
            self.refreshes = torch.zeros_like(self.last)
            self.ref = torch.empty_like(front)
        if self.n != n or self.t >= self.steps:
            raise RuntimeError("Unexpected sequence length or extra step")

        forced = self.t < self.warmup or self.t >= self.steps-self.tail
        self.ids = None  # None = all tokens, an empty tensor = no tokens
        if not forced:
            score = distance(self.mode, front, self.ref)
            expired = self.t - self.last >= self.max_age
            if self.global_only:
                if not bool((score > self.threshold) | expired[0]):
                    self.ids = self.last[:0]
            else:
                ids = ((score > self.threshold) | expired).nonzero().flatten()
                if ids.numel() < n:
                    self.ids = ids

        self.active = n if self.ids is None else self.ids.numel()
        # Wan squeezes a length-one axis. Duplicate a singleton for the block
        # kernels only, then discard its extra KV and output. No extra refresh.
        self.work = self.ids.repeat(2) if self.active == 1 else self.ids
        self.rows.append(dict(step=self.t+1, active=self.active, tokens=n,
                              fraction=self.active/n, forced=int(forced),
                              padding=int(self.active == 1)))
        if self.ids is None:
            self.ref.copy_(front)
        elif self.active:
            self.ref.index_copy_(1, self.ids, front.index_select(1, self.ids))

    def before_front(self, module, args):
        self.branch = self.get_branch()
        if self.branch != self.next_branch:
            raise RuntimeError("Requires separate conditional then unconditional CFG calls")
        x = args[0]
        if x.ndim != 3 or x.shape[0] != 1:
            raise ValueError("Expected one unsharded Wan video")
        if self.branch == "cond":
            self.input = x.clone()

    def start_middle(self, x, freqs, rope):
        if self.branch == "cond":
            self.select(x - self.input)
            self.input = None
        if x.shape[1] != self.n:
            raise RuntimeError("CFG token count changed")
        self.base = x
        if self.work is None or self.active == 0:
            return x
        self.freqs = tuple(v.index_select(0, self.work) for v in freqs)
        self.rope = None if rope is None else rope.index_select(0, self.work)
        return x.index_select(1, self.work)

    def attention(self, module, args):
        q, k, v = args
        key = (module, self.branch)
        if q.shape[1] != max(self.active, 2) or q.shape[1] != k.shape[1] or k.shape != v.shape:
            raise RuntimeError("Unexpected active QKV dimensions")
        if self.ids is None:
            if key not in self.kv:
                self.kv[key] = k.clone(), v.clone()
            else:
                self.kv[key][0].copy_(k)
                self.kv[key][1].copy_(v)
            return
        # Fresh keys already have the rotation for their original positions.
        ck, cv = self.kv[key]
        ck.index_copy_(1, self.ids, k[:, :self.active])
        cv.index_copy_(1, self.ids, v[:, :self.active])
        return q, ck, cv

    def merge(self, x):
        b = self.branch
        if self.ids is None:
            self.middle[b] = x - self.base
            full = x
        else:
            cache = self.middle[b]
            full = self.base + cache
            if self.active:
                active_out = x[:, :self.active]
                new = active_out - self.base.index_select(1, self.ids)
                cache.index_copy_(1, self.ids, new)
                full.index_copy_(1, self.ids, active_out)
        self.base = None
        if b == "cond":
            self.next_branch = "uncond"
        else:
            if self.ids is None:
                self.last.fill_(self.t)
                self.refreshes.add_(1)
            elif self.active:
                self.last.index_fill_(0, self.ids, self.t)
                self.refreshes.index_add_(0, self.ids, torch.ones_like(self.ids))
            self.t += 1
            self.next_branch = "cond"
        return full

    def wrap(self, original, first, final):
        def forward(hidden_states, encoder_hidden_states, temb, freqs_cis,
                    rope_cos_sin_cache=None):
            if temb.ndim != 3:
                raise ValueError("Expected Wan2.1 per-video timestep conditioning")
            x = hidden_states
            if first:
                x = self.start_middle(x, freqs_cis, rope_cos_sin_cache)
            if self.active:
                sparse = self.ids is not None
                x = original(x, encoder_hidden_states, temb,
                             self.freqs if sparse else freqs_cis,
                             rope_cos_sin_cache=self.rope if sparse else rope_cos_sin_cache)
            return self.merge(x) if final else x
        return forward

    @contextmanager
    def install(self, model, branch):
        if len(model.blocks) <= FRONT:
            raise ValueError("Expected a nonempty middle stack")
        self.get_branch = branch
        handles, restore = [], []
        try:
            handles.append(model.blocks[0].register_forward_pre_hook(self.before_front))
            for i in range(FRONT, len(model.blocks)):
                block = model.blocks[i]
                restore.append((block, block.__dict__.get("forward")))
                block.forward = self.wrap(block.forward, i == FRONT, i == len(model.blocks)-1)
                if not self.global_only:
                    handles.append(block.attn1.register_forward_pre_hook(self.attention))
            yield
            expected = 0 if self.global_only else 2*(len(model.blocks)-FRONT)
            if self.t != self.steps or self.next_branch != "cond" or len(self.kv) != expected:
                raise RuntimeError("Incomplete CFG, steps or KV caches")
        finally:
            for handle in handles:
                handle.remove()
            for block, old in restore:
                if old is None:
                    del block.forward
                else:
                    block.forward = old
            self.kv.clear()
            self.middle.clear()
            self.get_branch = self.input = self.ref = self.base = self.freqs = self.rope = None

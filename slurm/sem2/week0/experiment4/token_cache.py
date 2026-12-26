"""F0B0 token-local scheduling and sparse execution for eager Wan2.1 T2V."""
import math
from contextlib import contextmanager

import torch


ADAPTIVE = ("middle_step", "middle_sigma", "cfg_step", "cfg_sigma")


class TokenCache:
    def __init__(self, mode, sigmas, steps, threshold, interval=2, max_age=10,
                 warmup=2, tail=2, guidance=6.0):
        if mode not in ("fixed", *ADAPTIVE):
            raise ValueError(mode)
        if not (2 <= warmup <= steps and 0 <= tail <= steps-warmup
                and 1 <= interval <= max_age and math.isfinite(threshold) and threshold >= 0):
            raise ValueError("Invalid cache settings")
        self.mode, self.steps, self.threshold = mode, steps, threshold
        self.signal, _, self.distance = mode.partition("_")
        self.interval, self.max_age = interval, max_age
        self.warmup, self.tail, self.guidance = warmup, tail, guidance
        self.sigma = torch.as_tensor(sigmas).detach().float().flatten()[:steps]
        if len(self.sigma) != steps or not (self.sigma.diff() < 0).all():
            raise ValueError("Expected decreasing scheduler sigmas")
        self.kv, self.residual, self.pending = {}, {}, {}
        self.rows = []
        self.t = 0
        self.probing = False

    def select(self, x):
        count = x.shape[1]
        if self.t == 0:
            if count < 2:
                raise ValueError("Expected at least two tokens")
            self.n = count
            self.sigma = self.sigma.to(x.device)
            self.last = torch.full((count,), -1, dtype=torch.long, device=x.device)
            self.rate = torch.zeros(count, device=x.device, dtype=torch.float32)
            self.refreshes = torch.zeros_like(self.last)
        if self.n != count or self.t >= self.steps:
            raise RuntimeError("Unexpected token grid or extra timestep")
        self.age = self.t - self.last
        self.elapsed = ((self.sigma[self.last] - self.sigma[self.t])
                        if self.distance == "sigma" and self.t else self.age.float())
        forced = self.t < self.warmup or self.t >= self.steps - self.tail
        self.ids = None
        promoted = False
        if not forced:
            mask = (self.age >= self.interval if self.mode == "fixed"
                    else self.rate * self.elapsed > self.threshold)
            ids = (mask | (self.age >= self.max_age)).nonzero().flatten()
            # Wan squeezes dimension 1 before splitting heads. Avoid a singleton.
            if ids.numel() == 1:
                extra = self.age.index_fill(0, ids, -1).argmax().view(1)
                ids = torch.cat((ids, extra)).sort().values
                promoted = True
            if ids.numel() < count:
                self.ids = ids
        self.active = self.n if self.ids is None else self.ids.numel()
        self.rows.append(dict(step=self.t+1, active=self.active, tokens=self.n,
                              fraction=self.active/self.n, forced=int(forced),
                              promoted=int(promoted)))

    def take(self, x):
        return x if self.ids is None else x.index_select(1, self.ids)

    def attention(self, module, args):
        q, k, v = args
        key = (module, self.branch)
        if q.shape[1] != self.active or k.shape[1] != self.active or v.shape[1] != self.active:
            raise RuntimeError("Unexpected active QKV shape")
        if self.ids is None:
            if key not in self.kv:
                self.kv[key] = (k.detach().clone(), v.detach().clone())
            else:
                self.kv[key][0].copy_(k)
                self.kv[key][1].copy_(v)
            return
        # K is already rotated at its original video position.
        ck, cv = self.kv[key]
        ck.index_copy_(1, self.ids, k)
        cv.index_copy_(1, self.ids, v)
        return q, ck, cv

    def start(self, x, branch, freqs, rope):
        if x.ndim != 3 or x.shape[0] != 1 or branch in self.pending:
            raise RuntimeError("Expected one video and separate CFG calls")
        if not self.pending:
            self.select(x)
        self.branch = branch
        self.raw = x
        self.probe = None
        self.change = None
        if self.ids is not None and self.active:
            self.freqs = tuple(v.index_select(0, self.ids) for v in freqs)
            self.rope = None if rope is None else rope.index_select(0, self.ids)
        return self.take(x)

    def merge(self, out):
        # Preserve the original full-precision active outputs in the denoising path.
        raw = self.raw
        b = self.branch
        if self.active == 0:
            return raw + self.residual[b]
        base = self.take(raw)
        fresh = out - base
        if b in self.residual:
            cache = self.residual[b]
            if self.signal == "middle" and b == "cond":
                self.change = (fresh.float() - self.take(cache).float()).abs().mean(-1)[0]
            if self.signal == "cfg":
                self.probe = base + self.take(cache)
            if self.ids is None:
                cache.copy_(fresh)
            else:
                cache.index_copy_(1, self.ids, fresh)
        else:
            self.residual[b] = fresh
        if self.ids is None:
            return out
        merged = raw + self.residual[b]
        merged.index_copy_(1, self.ids, out)
        return merged

    def norm_args(self, module, args):
        if not self.probing:
            self.params = args[1:]

    def projected(self, module, args, result):
        if self.probing:
            return
        if self.probe is not None:
            self.probing = True
            try:
                stale = module(self.model.norm_out(self.probe, *self.params))[0]
                self.change = self.take(result[0]).float() - stale.float()
            finally:
                self.probing = False
        self.pending[self.branch] = self.change
        self.raw = self.probe = self.change = None
        if len(self.pending) == 2:
            self.commit()

    def commit(self):
        if self.t and self.active and self.mode != "fixed":
            delta = self.pending["cond"]
            if self.signal == "cfg":
                other = self.pending["uncond"]
                delta = (other + self.guidance * (delta-other)).abs().mean(-1)[0]
            if self.ids is None:
                self.rate.copy_(delta / self.elapsed)
            else:
                self.rate.index_copy_(0, self.ids, delta / self.elapsed.index_select(0, self.ids))
        if self.ids is None:
            self.last.fill_(self.t)
            self.refreshes.add_(1)
        else:
            self.last.index_fill_(0, self.ids, self.t)
            self.refreshes.index_add_(0, self.ids, torch.ones_like(self.ids))
        self.pending.clear()
        self.t += 1

    def wrap(self, original, first, final, branch):
        def forward(hidden_states, encoder_hidden_states, temb, freqs_cis,
                    rope_cos_sin_cache=None):
            if temb.ndim != 3:
                raise ValueError("Expected per-video Wan2.1 timestep modulation")
            x = hidden_states
            if first:
                x = self.start(x, branch(), freqs_cis, rope_cos_sin_cache)
            if self.active:
                sparse = self.ids is not None
                x = original(x, encoder_hidden_states, temb,
                             self.freqs if sparse else freqs_cis,
                             rope_cos_sin_cache=self.rope if sparse else rope_cos_sin_cache)
            return self.merge(x) if final else x
        return forward

    @contextmanager
    def install(self, model, branch):
        self.model = model
        handles, restore = [], []
        try:
            for i, block in enumerate(model.blocks):
                restore.append((block, block.__dict__.get("forward")))
                block.forward = self.wrap(block.forward, i == 0, i == len(model.blocks)-1, branch)
                handles.append(block.attn1.register_forward_pre_hook(self.attention))
            handles.append(model.norm_out.register_forward_pre_hook(self.norm_args))
            handles.append(model.proj_out.register_forward_hook(self.projected))
            yield
            if self.t != self.steps or self.pending or len(self.kv) != 2*len(model.blocks):
                raise RuntimeError("Incomplete steps, CFG branches or attention caches")
            if not torch.isfinite(self.rate).all():
                raise RuntimeError("Nonfinite history rates")
        finally:
            for handle in handles:
                handle.remove()
            for block, old in restore:
                if old is None:
                    del block.forward
                else:
                    block.forward = old
            self.kv.clear()
            self.residual.clear()
            self.pending.clear()
            self.model = None

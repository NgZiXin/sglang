"""Cache only pre-gate self-attention outputs in eager Wan 2.1."""
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment26"))
from time_cache import STEPS, TimeCache


class AttentionCache(TimeCache):
    def __init__(self, sigmas, timesteps):
        super().__init__(sigmas, timesteps, alpha=0.5)
        self.outputs = {}
        self.queries = 0

    def begin(self, x, branch):
        if x.ndim != 3 or x.shape[0] != 1 or branch in self.pending:
            raise RuntimeError("Expected one video and separate CFG branches")
        if not self.pending:
            self.select(x)
        self.branch = branch
        self.raw = x
        self.probe = self.change = None

    def finish(self, x):
        # Only the historical CFG estimator sees a stale final residual.
        # Wan always passes the full current hidden state to its output head.
        if not self.active:
            return
        base = self.take(self.raw)
        delta = self.take(x) - base
        if self.branch not in self.residual:
            self.residual[self.branch] = delta
            return
        previous = self.residual[self.branch]
        self.probe = base + self.take(previous)
        if self.ids is None:
            previous.copy_(delta)
        else:
            previous.index_copy_(1, self.ids, delta)

    def query_projection(self, original):
        def forward(x):
            if self.ids is None:
                return original(x)
            if not self.active:
                return torch.zeros_like(x), None
            active, bias = original(self.take(x))
            # Wan rotates Q and K together at the original video positions.
            # Zero placeholders are discarded before the attention kernel.
            full = active.new_zeros((1, self.n, active.shape[-1]))
            return full.index_copy_(1, self.ids, active), bias
        return forward

    def self_attention(self, original):
        def forward(q, k, v):
            if q.shape[1] != self.n or k.shape[1] != self.n or v.shape[1] != self.n:
                raise RuntimeError("Expected full-grid Q, K and V before selection")
            if not self.active:
                return q[:, :0]
            self.queries += self.active
            return original(self.take(q), k, v)
        return forward

    def output_projection(self, original, layer):
        def forward(x):
            key = (layer, self.branch)
            if x.shape[1] != self.active:
                raise RuntimeError("Unexpected self-attention output length")
            if not self.active:
                return self.outputs[key].clone(), None
            active, bias = original(x)
            if self.ids is None:
                self.outputs[key] = active.detach().clone()
                return active, bias
            cache = self.outputs[key]
            cache.index_copy_(1, self.ids, active)
            # Return all positions before the native gate, cross-attention and FFN.
            return cache.clone(), bias
        return forward

    @contextmanager
    def install(self, model, branch):
        self.model = model
        restore, handles = [], []

        def patch(module, forward):
            restore.append((module, module.__dict__.get("forward")))
            module.forward = forward

        def start_step(module, args):
            self.begin(args[0], branch())

        def end_step(module, args, result):
            self.finish(result)

        try:
            handles.append(model.blocks[0].register_forward_pre_hook(start_step))
            handles.append(model.blocks[-1].register_forward_hook(end_step))
            for i, block in enumerate(model.blocks):
                patch(block.to_q, self.query_projection(block.to_q.forward))
                patch(block.attn1, self.self_attention(block.attn1.forward))
                patch(block.to_out, self.output_projection(block.to_out.forward, i))
            handles.append(model.norm_out.register_forward_pre_hook(self.norm_args))
            handles.append(model.proj_out.register_forward_hook(self.projected))
            yield
            if (self.t != self.steps or self.pending or len(self.outputs) != 2*len(model.blocks)
                    or not torch.isfinite(self.rate).all()):
                raise RuntimeError("Invalid self-attention history")
        finally:
            for handle in handles:
                handle.remove()
            for module, old in reversed(restore):
                if old is None:
                    del module.forward
                else:
                    module.forward = old
            self.outputs.clear()
            self.residual.clear()
            self.pending.clear()
            self.model = None

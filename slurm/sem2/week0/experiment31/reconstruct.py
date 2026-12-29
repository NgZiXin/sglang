"""Wan 2.1 sparse queries with per-layer residual reconstruction of skipped KV."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment26"))
from time_cache import STEPS, TimeCache


def rotated_keys(k, rope):
    from sglang.multimodal_gen.runtime.layers.rotary_embedding.utils import (
        apply_flashinfer_rope_qk_inplace,
    )
    # The paired rotary kernel needs a separate Q buffer. No skipped Q projection.
    _, k = apply_flashinfer_rope_qk_inplace(torch.zeros_like(k), k, rope, is_neox=False)
    return k


def project(block, x, temb, rope):
    if block.tp_rmsnorm or temb.ndim != 3:
        raise ValueError("Expected single-GPU Wan 2.1 modulation")
    shift, scale = (block.scale_shift_table + temb.float()).chunk(6, dim=1)[:2]
    h = block.norm1(x, shift, scale)
    k, _ = block.to_k(h)
    v, _ = block.to_v(h)
    if block.norm_k is not None:
        k = block.norm_k(k)
    shape = (block.local_num_heads, block.dim_head)
    # Retain the sequence dimension even for a single skipped position.
    k = k.unflatten(2, shape)
    v = v.unflatten(2, shape)
    return rotated_keys(k, rope), v


class ReconstructedCache(TimeCache):
    def __init__(self, sigmas, timesteps):
        super().__init__(sigmas, timesteps, alpha=0.5)
        self.reconstructed = 0

    def start(self, x, branch, freqs, rope):
        active_input = super().start(x, branch, freqs, rope)
        self.active_input = active_input
        if self.ids is not None and self.active:
            if not self.pending:
                skip = torch.ones(self.n, dtype=torch.bool, device=x.device)
                skip.index_fill_(0, self.ids, False)
                self.skip = skip.nonzero().flatten()
            self.skip_input = x.index_select(1, self.skip)
            if rope is None:
                rope = torch.cat(freqs, dim=-1).float().contiguous()
            self.skip_rope = rope.index_select(0, self.skip)
        return active_input

    def wrap(self, original, first, final, branch):
        block = original.__self__

        def run(x, context, temb, freqs, rope_cos_sin_cache=None):
            # Use the shared engine's per-attention, per-branch storage for
            # input residuals instead of retaining K and V across steps.
            key = (block.attn1, self.branch)
            if first:
                self.kv[key] = None  # The first layer has zero input residual.
            elif self.ids is None:
                self.kv[key] = x - self.raw
            else:
                self.kv[key].index_copy_(1, self.ids, x - self.active_input)
            self.block, self.temb = block, temb
            return original(x, context, temb, freqs, rope_cos_sin_cache=rope_cos_sin_cache)

        return super().wrap(run, first, final, branch)

    def attention(self, module, args):
        if self.ids is None:
            return
        q, k, v = args
        if self.block.attn1 is not module or q.shape[1] != self.active:
            raise RuntimeError("Unexpected sparse attention")
        residual = self.kv[module, self.branch]
        x = self.skip_input
        if residual is not None:
            x = x + residual.index_select(1, self.skip)
        sk, sv = project(self.block, x, self.temb, self.skip_rope)

        def combine(active, skipped):
            full = active.new_empty((1, self.n, *active.shape[2:]))
            full.index_copy_(1, self.ids, active)
            full.index_copy_(1, self.skip, skipped)
            return full

        self.reconstructed += self.skip.numel()
        return q, combine(k, sk), combine(v, sv)

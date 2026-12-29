"""Wan 2.1 sparse queries with two sources for skipped KV projections."""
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
    def __init__(self, sigmas, timesteps, policy="residual"):
        if policy not in ("residual", "kv_only", "block_output"):
            raise ValueError(policy)
        self.policy = policy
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
            # Block i's input is block i-1's output. Store it once per CFG
            # branch, either directly or as a residual from the patch embedding.
            key = (block.attn1, self.branch)
            if first:
                self.kv[key] = None  # The first layer has zero input residual.
            elif self.ids is None:
                self.kv[key] = x - self.raw if self.policy == "residual" else x.clone()
            else:
                value = x - self.active_input if self.policy == "residual" else x
                self.kv[key].index_copy_(1, self.ids, value)
            self.block, self.temb = block, temb
            return original(x, context, temb, freqs, rope_cos_sin_cache=rope_cos_sin_cache)

        return super().wrap(run, first, final, branch)

    def merge(self, out):
        if self.policy != "block_output":
            return super().merge(out)
        # The shared engine clears this per-branch store when the run ends.
        # Here it contains absolute final-block outputs, including the skip path.
        cache = self.residual.get(self.branch)
        if cache is None:
            if self.ids is not None:
                raise RuntimeError("Expected a dense first step")
            self.residual[self.branch] = out.clone()
            return out
        if not self.active:
            return cache.clone()
        # Compare fresh and reused outputs under the same current output head.
        # Snapshot before overwriting, including on full refreshes.
        self.probe = self.take(cache).clone()
        if self.ids is None:
            cache.copy_(out)
            return out
        cache.index_copy_(1, self.ids, out)
        return cache.clone()

    def attention(self, module, args):
        if self.ids is None:
            return
        q, k, v = args
        if self.block.attn1 is not module or q.shape[1] != self.active:
            raise RuntimeError("Unexpected sparse attention")
        saved = self.kv[module, self.branch]
        x = self.skip_input
        if saved is not None:
            previous = saved.index_select(1, self.skip)
            x = x + previous if self.policy == "residual" else previous
        sk, sv = project(self.block, x, self.temb, self.skip_rope)

        def combine(active, skipped):
            full = active.new_empty((1, self.n, *active.shape[2:]))
            full.index_copy_(1, self.ids, active)
            full.index_copy_(1, self.skip, skipped)
            return full

        self.reconstructed += self.skip.numel()
        return q, combine(k, sk), combine(v, sv)

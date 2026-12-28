"""Use first-block KV drift to decide when to override sparse selection."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment26"))
from time_cache import STEPS, TimeCache


def first_kv(block, x, temb):
    # Wan 2.1, one GPU. The first self-attention precedes text cross-attention,
    # so these projections are shared by both CFG branches.
    if temb.ndim != 3 or block.tp_rmsnorm:
        raise ValueError("Expected Wan 2.1 per-video modulation on one GPU")
    shift, scale = (block.scale_shift_table + temb.float()).chunk(6, dim=1)[:2]
    h = block.norm1(x, shift, scale)
    k = block.norm_k(block.to_k(h)[0])
    v = block.to_v(h)[0]
    # At a fixed position RoPE is the same orthogonal map on both keys.
    return k, v


def distance(current, reference):
    # Euclidean distance of the concatenated (K,V) vector at each position.
    dk, dv = (a.float() - b.float() for a, b in zip(current, reference))
    return (dk.square_().sum(-1) + dv.square_().sum(-1)).sqrt_()[0]


class DriftCache(TimeCache):
    def __init__(self, sigmas, timesteps):
        super().__init__(sigmas, timesteps, alpha=0.5)
        self.previous = None
        self.cached = None

    def wrap(self, original, first, final, branch):
        live = super().wrap(original, first, final, branch)
        if not first:
            return live

        def forward(hidden_states, encoder_hidden_states, temb, freqs_cis,
                    rope_cos_sin_cache=None):
            if not self.pending:
                self.temb = temb
            return live(hidden_states, encoder_hidden_states, temb, freqs_cis,
                        rope_cos_sin_cache)
        return forward

    def select(self, x):
        super().select(x)
        row = self.rows[-1]
        row.update(proposed_fraction=row["fraction"], proposed_promoted=row["promoted"],
                   skipped_drift=0., step_drift=0., dynamic_full=0)
        # Only step 4 is needed to initialise both histories. The tail is dense.
        if self.t < self.warmup - 1 or self.t >= self.steps - self.tail:
            return
        current = first_kv(self.model.blocks[0], x, self.temb)
        if self.ids is not None:
            drift = distance(current, self.cached)
            drift.index_fill_(0, self.ids, 0.)
            step = distance(current, self.previous).sum()
            skipped, total = torch.stack((drift.sum(), step)).tolist()
            row.update(skipped_drift=skipped, step_drift=total)
            if skipped > total:
                self.ids = None
                self.active = self.n
                self.selected[-1] = None
                row.update(active=self.n, fraction=1., promoted=0, dynamic_full=1)

        if self.ids is None:
            self.cached = tuple(v.clone() for v in current)
        else:
            for old, new in zip(self.cached, current):
                old.index_copy_(1, self.ids, new.index_select(1, self.ids))
        self.previous = current

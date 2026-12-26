"""Per-token input scores on top of Experiment 4's sparse Wan implementation."""
from pathlib import Path
import sys

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiment4"))
from token_cache import TokenCache

INPUTS = ("raw", "normalized", "modulated", "same_timestep")


def rel_l1(now, ref):
    old = ref.float()
    return (now.float()-old).abs().mean(-1)[0] / old.abs().mean(-1)[0].clamp_min(1e-8)


class InputCache(TokenCache):
    def __init__(self, mode, *args, **kwargs):
        if mode not in (*INPUTS, "cfg_sigma"):
            raise ValueError(mode)
        self.policy = mode
        # The fixed path skips historical residual probes. We supply its mask.
        super().__init__("fixed" if mode in INPUTS else mode, *args, **kwargs)
        self.ages = []

    def wrap(self, original, first, final, branch):
        wrapped = super().wrap(original, first, final, branch)
        if not first or self.policy == "cfg_sigma":
            return wrapped

        def forward(hidden_states, encoder_hidden_states, temb, freqs_cis,
                    rope_cos_sin_cache=None):
            if not self.pending:
                if branch() != "cond":
                    raise RuntimeError("Expected conditional branch first")
                self.temb = temb
            return wrapped(hidden_states, encoder_hidden_states, temb, freqs_cis,
                           rope_cos_sin_cache)
        return forward

    def feature(self, x):
        if self.policy == "raw":
            return x
        block = self.model.blocks[0]
        shift, scale = (block.scale_shift_table + self.temb.float()).chunk(6, dim=1)[:2]
        if self.policy == "normalized":
            shift, scale = torch.zeros_like(shift), torch.zeros_like(scale)
        return block.norm1(x, shift, scale)

    def select(self, x):
        if self.policy == "cfg_sigma":
            return super().select(x)
        direct = self.policy == "same_timestep"
        if self.t == 0:
            super().select(x)
            self.ref = (x if direct else self.feature(x)).detach().clone()
            self.acc = torch.zeros_like(self.rate)
            return
        if self.n != x.shape[1] or self.t >= self.steps:
            raise RuntimeError("Unexpected grid or extra step")
        self.age = self.t - self.last
        now = self.feature(x)
        if direct:
            # Both raw inputs are transformed with the current step's parameters.
            score = rel_l1(now, self.feature(self.ref))
        else:
            self.acc.add_(rel_l1(now, self.ref))
            self.ref.copy_(now)
            score = self.acc
        forced = self.t < self.warmup or self.t >= self.steps-self.tail
        self.ids = None
        promoted = False
        if not forced:
            ids = ((score >= self.threshold) | (self.age >= self.max_age)).nonzero().flatten()
            if ids.numel() == 1:
                extra = self.age.index_fill(0, ids, -1).argmax().view(1)
                ids = torch.cat((ids, extra)).sort().values
                promoted = True
            if ids.numel() < self.n:
                self.ids = ids
        self.active = self.n if self.ids is None else self.ids.numel()
        if direct:
            if self.ids is None:
                self.ref.copy_(x)
            elif self.active:
                self.ref.index_copy_(1, self.ids, self.take(x))
        elif self.ids is None:
            self.acc.zero_()
        else:
            self.acc.index_fill_(0, self.ids, 0.)
        self.rows.append(dict(step=self.t+1, active=self.active, tokens=self.n,
                              fraction=self.active/self.n, forced=int(forced),
                              promoted=int(promoted)))

    def commit(self):
        super().commit()
        # Age after both CFG branches. A refreshed token has age zero.
        self.ages.append((self.t-1-self.last).to(torch.int16))

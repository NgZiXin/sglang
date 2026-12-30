"""CPU exercise of actual hooks, two branches, partial/empty/full steps."""
import csv
import math
from pathlib import Path

import torch
from torch import nn

from generate import Sensitivity


class Attention(nn.Module):
    def forward(self, q, k, v):
        return q + v.mean(1, keepdim=True)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = Attention()

    def forward(self, hidden_states, encoder_hidden_states, temb, freqs_cis,
                rope_cos_sin_cache=None):
        return self.attn1(hidden_states, hidden_states, hidden_states)


class Head(nn.Module):
    def forward(self, x):
        return x, None


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])
        self.norm_out = nn.Identity()
        self.proj_out = Head()

    def forward(self, x):
        for block in self.blocks:
            x = block(x, None, x, (torch.arange(4),), rope_cos_sin_cache=None)
        return self.proj_out(self.norm_out(x))[0]


def test_policy():
    with (Path(__file__).resolve().parents[1]/"experiment19"/"schedule.txt").open() as f:
        schedule = list(csv.DictReader(f))
    state = Sensitivity([int(r["timestep"]) for r in schedule])
    model = Model()
    with state.install(model, lambda: branch):
        for step in range(1,51):
            if step == 6:
                state.rate[:] = torch.tensor([0., 20., 0., 20.])
            if step == 8:
                # An RSS score below 0.10 would cross the threshold linearly.
                state.rate[:] = torch.tensor([3., 10., 3., 10.])
            if step in (7,50):
                state.rate.zero_()
            for branch in ("cond", "uncond"):
                x = torch.arange(4.).view(1,4,1) + step + (branch == "cond")
                key = (model.blocks[0].attn1, branch)
                if step > 1:
                    old = state.residual[branch].clone()
                    kv = state.kv[key][0].clone()
                out = model(x)
                if step == 6:
                    assert torch.equal(state.ids, torch.tensor([1,3]))
                    assert torch.equal(out[:,::2], (x+old)[:,::2])
                    assert torch.equal(state.kv[key][0][:,::2], kv[:,::2])
                    assert torch.equal(state.kv[key][0][:,1::2], x[:,1::2])
                if step == 7:
                    assert torch.equal(out, x+old)
                    assert torch.allclose(state.elapsed, torch.tensor([
                        math.hypot(state.delta[5],state.delta[6]),state.delta[6]]*2))
            if step == 8:
                assert torch.equal(state.ids, torch.tensor([1,3]))
                assert 3*sum(state.delta[5:8]) > .10
                assert 3*math.hypot(*state.delta[5:8]) < .10
            assert state.t == step
            if step == 5:
                # Both toy blocks add the mean, making the residual 3*mean(x).
                assert torch.allclose(state.rate, torch.full((4,),3/state.delta[4]),rtol=1e-5)
    alt = Sensitivity([int(r["timestep"]) for r in schedule], warmup=4)
    with alt.install(model, lambda: branch):
        for step in range(1,51):
            if step == 5:
                alt.rate.zero_()
            for branch in ("cond", "uncond"):
                model(torch.ones(1,4,1)*step)
    assert alt.masks()[:4].all() and not alt.masks()[4].any()
    masks = state.masks()
    assert masks[:5].all() and not masks[6].any() and not masks[-1].any()
    assert [r["active"] for r in state.rows] == masks.sum(1).tolist()


if __name__ == "__main__":
    test_policy()
    print("Experiment 44 CPU checks passed")

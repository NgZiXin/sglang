"""CPU exercise of actual hooks, two branches, partial/empty/full steps."""
import csv
from pathlib import Path

import torch
from torch import nn

from hybrid import Hybrid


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


def test_hybrid():
    with (Path(__file__).resolve().parents[1]/"experiment19"/"schedule.txt").open() as f:
        schedule = list(csv.DictReader(f))
    state = Hybrid(torch.arange(50,0,-1), [1., 0.])
    model = Model()
    e0 = torch.ones(1, dtype=torch.float64)
    expected = [1,2,3,4,5,7,9,12,16,20,25,29,33,36,38,40,42,44,46,47,48,49,50]
    partial = [6,8,11,14,18,23,27,31,35,37,39,41,43,45]
    with state.install(model, lambda: branch):
        for step, row in enumerate(schedule, 1):
            if step > 5:
                e0 = e0 * (1+float(row["e0_poly"]))
            if step in partial:
                # Exercise empty and all-active partial events as well.
                state.rate[:] = torch.tensor([0., 1., 0., 1.])
                if step == 8:
                    state.rate.zero_()
                elif step == 11:
                    state.rate.fill_(1.)
            old = {k: tuple(t.clone() for t in v) for k,v in state.kv.items()}
            for branch in ("cond", "uncond"):
                x = torch.arange(4.).view(1,4,1) + step + (branch == "cond")
                state.observe(e0)
                before = state.residual[branch].clone() if step > 1 else None
                out = model(x)
                if step not in expected:
                    if step not in partial or step == 8:
                        assert torch.equal(out, x+before)
                    elif step != 11:
                        assert torch.equal(state.ids, torch.tensor([1,3]))
                        assert torch.equal(state.residual[branch][:,::2], before[:,::2])
                        assert not torch.equal(state.residual[branch][:,1::2], before[:,1::2])
            if step not in expected:
                for k, pair in old.items():
                    assert all(torch.equal(a,b) for a,b in zip(state.kv[k], pair))
            assert state.t == step
    assert [r["step"] for r in state.rows if r["decision"]=="full"] == expected
    assert [r["step"] for r in state.rows if r["decision"]=="partial"] == partial
    assert state.rows[7]["active"] == 0 and state.rows[10]["active"] == 4


if __name__ == "__main__":
    test_hybrid()
    print("Experiment 42 CPU checks passed")

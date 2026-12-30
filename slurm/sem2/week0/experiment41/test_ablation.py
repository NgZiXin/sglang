"""CPU exercise of actual hooks, two branches, partial/empty/full steps."""
import csv
from pathlib import Path

import torch
from torch import nn

from generate import Ablation, combine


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


def run(mode, masks):
    with (Path(__file__).resolve().parents[1]/"experiment26"/"schedule.txt").open() as f:
        times = [int(r["timestep"]) for r in csv.DictReader(f)]
    state = Ablation(torch.arange(50,0,-1), times, mode, masks)
    model = Model()
    with state.install(model, lambda: branch):
        for i in range(50):
            for branch in ("cond", "uncond"):
                x = torch.arange(4.).view(1,4,1) + i + (branch == "cond")
                state.reference = True
                ref = model(x)
                state.reference = False
                got = model(x)
                if masks is not None:
                    mask = masks[i]
                    if mode == "perfect_kv":
                        assert torch.equal(got[:, mask], ref[:, mask])
                    if i == 4:
                        assert not torch.equal(got[:, ~mask], ref[:, ~mask])
                        if mode == "perfect_output":
                            assert not torch.equal(got[:, mask], ref[:, mask])
            assert state.t == i+1
    if masks is not None:
        assert torch.equal(torch.from_numpy(state.masks()), masks)


if __name__ == "__main__":
    masks = torch.ones(50,4,dtype=torch.bool)
    masks[4:48:2,1:3] = False
    masks[5] = False
    run("original", None)
    for mode in ("perfect_kv", "perfect_output"):
        run(mode, masks)
    ref = torch.ones(1,2,1,4,4)
    out, errors = combine("perfect_output", ref*3, ref, masks[4])
    assert errors["inactive_mae"] == 0 and errors["active_mae"] == 2
    assert out[0,0,0].tolist() == [[3,3,1,1]]*2 + [[1,1,3,3]]*2
    print("Experiment 41 CPU checks passed")

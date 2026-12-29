import csv
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from reconstruct import ReconstructedCache
from test_sparse import Tiny, Attention


class Pair(nn.Module):
    def forward(self, x):
        return 2*x, None


class Heads(Attention):
    def forward(self, q, k, v):
        self.seen = (q.clone(), k.clone(), v.clone())
        return nn.functional.scaled_dot_product_attention(
            q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)).transpose(1,2)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = Heads()
        self.tp_rmsnorm = False
        self.local_num_heads, self.dim_head = 1, 2
        self.scale_shift_table = torch.zeros(1, 6, 2)
        self.to_k = self.to_v = Pair()
        self.norm_k = lambda k: k/2
        self.norm1 = lambda x, shift, scale: x*(1+scale)+shift

    def forward(self, x, context, temb, freqs, rope_cos_sin_cache=None):
        self.last_input = x.clone()
        h = x*(1+temb[:,1:2])+temb[:,:1]
        k = h + rope_cos_sin_cache
        a = self.attn1(x.unsqueeze(2), k.unsqueeze(2), (2*h).unsqueeze(2))
        return x + context*.2 + a.flatten(2)*.05


class WanLike(Tiny):
    def forward(self, x, negative):
        pos = torch.arange(x.shape[1], dtype=x.dtype).view(-1, 1)
        temb = x.clone()
        for block in self.blocks:
            x = block(x, -1 if negative else 1, temb, (pos, -pos),
                      rope_cos_sin_cache=torch.cat((pos, -pos), 1))
        return self.proj_out(self.norm_out(x, 1, 3))[0]


class TestReconstruction(unittest.TestCase):
    @patch("reconstruct.rotated_keys", side_effect=lambda k,r: k+r[None,:,None,:])
    def test_multistep(self, rotate):
        with (Path(__file__).resolve().parents[1]/"experiment26/schedule.txt").open() as f:
            grid = [int(r["timestep"]) for r in csv.DictReader(f)]
        state = ReconstructedCache(torch.tensor(grid)/1000, grid)
        model = WanLike()
        model.blocks = nn.ModuleList([Layer(), Layer(), Layer()])
        stored = {}
        expected = 0
        pos = torch.arange(6.).view(-1,1)
        rope = torch.cat([pos,-pos],-1)
        with state.install(model, lambda: branch):
            for t in range(50):
                ids = list(range(6))
                if 4 <= t < 48:
                    ids = [[1,3], [0,1,2,3,5], [], [0,4], list(range(6))][(t-4)%5]
                    state.rate.zero_()
                    state.rate[ids] = 1000.
                idx = torch.tensor(ids, dtype=torch.long)
                x = torch.arange(12.).view(1,6,2)/20 + t*.01
                for branch in ("cond","uncond"):
                    output = model(x, branch == "uncond")
                    self.assertTrue(torch.isfinite(output).all())
                    if not ids:
                        continue
                    for layer in model.blocks:
                        expected += 6-len(ids)
                        key = layer,branch
                        if key not in stored:
                            stored[key] = torch.zeros_like(x)
                        full = x + stored[key]
                        full[:,idx] = layer.last_input
                        stored[key][:,idx] = layer.last_input - x[:,idx]
                        h = full*(1+x[:,1:2])+x[:,:1]
                        q,k,v = layer.attn1.seen
                        self.assertEqual(q.shape[1],len(ids))
                        torch.testing.assert_close(k.squeeze(2),h+rope)
                        torch.testing.assert_close(v.squeeze(2),2*h)
        self.assertEqual(state.reconstructed,expected)
        self.assertTrue(rotate.called)
        self.assertFalse(state.kv)

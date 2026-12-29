import csv
import unittest
from pathlib import Path

import torch
from torch import nn

from sa_cache import AttentionCache
from test_sparse import Tiny


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.sizes = []

    def forward(self, x):
        self.sizes.append(x.shape[1])
        return .75*x, None


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.sizes = []

    def forward(self, q, k, v):
        self.sizes.append((q.shape[1], k.shape[1], v.shape[1]))
        return nn.functional.scaled_dot_product_attention(
            q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)).transpose(1,2)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q, self.to_out = Projection(), Projection()
        self.attn1 = Attention()
        self.cache = {}
        self.sizes = []

    def forward(self, x, gate, context, mask=None):
        pos = torch.arange(6).view(1,6,1)*.07
        q = self.to_q(x)[0] + pos
        k, v = x + pos, .3*x
        a = self.attn1(q.unsqueeze(2), k.unsqueeze(2), v.unsqueeze(2))
        y = self.to_out(a.flatten(2))[0].squeeze(1)
        if mask is not None:  # Independent reference runs dense Q, then selects.
            if context in self.cache:
                y = torch.where(mask.view(1,-1,1), y, self.cache[context])
            self.cache[context] = y
        self.sizes.append(y.shape[1])
        x = x + y*gate
        x = x + context*.08*torch.sigmoid(x)
        return x + .05*torch.tanh(x)


class Video(Tiny):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block(), Block()])

    def forward(self, x, gate, context, mask=None):
        for block in self.blocks:
            x = block(x, gate, context, mask)
        return self.proj_out(self.norm_out(x,1,3))[0]


def state():
    with (Path(__file__).resolve().parents[1]/"experiment26/schedule.txt").open() as f:
        grid = [int(r["timestep"]) for r in csv.DictReader(f)]
    return AttentionCache(torch.tensor(grid)/1000, grid)


class Tests(unittest.TestCase):
    def test_sparse_matches_dense_then_replace(self):
        cache = state()
        live, ref = Video(), Video()
        expected = []
        with cache.install(live, lambda: branch):
            for t in range(50):
                mask = torch.ones(6, dtype=torch.bool)
                if 4 <= t < 48:
                    ids = [[1,3], [], [0,1,2,3,5], list(range(6))][t%4]
                    mask.zero_()
                    mask[ids] = True
                    cache.rate.zero_()
                    cache.rate[ids] = 1000
                x = torch.arange(12.).reshape(1,6,2)/10 + .01*t
                gate = .1 + t*.007
                for branch, context in (("cond",1), ("uncond",-1)):
                    actual = live(x, gate, context)
                    target = ref(x, gate, context, mask)
                    torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-5)
                    if mask.any():
                        expected.append(int(mask.sum()))
        self.assertEqual(cache.queries, sum(expected)*3)
        for block in live.blocks:
            self.assertEqual(block.sizes, [6]*100)
            self.assertEqual(block.to_q.sizes, expected)
            self.assertEqual(block.to_out.sizes, expected)
            self.assertEqual(block.attn1.sizes, [(a,6,6) for a in expected])
        self.assertFalse(cache.outputs)
        torch.testing.assert_close(live(x, gate, 1), Video()(x, gate, 1))

    def test_cleanup(self):
        cache, model = state(), Video()
        with self.assertRaisesRegex(RuntimeError,"abort"):
            with cache.install(model, lambda: "cond"):
                raise RuntimeError("abort")
        for block in model.blocks:
            for module in (block.to_q,block.attn1,block.to_out):
                self.assertNotIn("forward",module.__dict__)
        self.assertEqual(cache.model, None)

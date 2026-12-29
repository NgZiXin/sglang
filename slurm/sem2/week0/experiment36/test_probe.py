import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import generate as g
from summarize import summarize


class Attention(nn.Module):
    def forward(self, q, k, v):
        return (q + k.mean(1, keepdim=True) + v.mean(1, keepdim=True))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = Attention()

    def forward(self, x, t):
        z = x.unsqueeze(2).bfloat16()
        self.attn1(z,z,z)
        return x + t


class Head(nn.Module):
    def forward(self, x):
        return x, None


class Tests(unittest.TestCase):
    def test_bfloat16_export(self):
        for shape in [(240,), (480, 5), (32760,)]:
            values = torch.full(shape, 0.125, dtype=torch.bfloat16)
            result = g.as_numpy(values)
            self.assertEqual(result.dtype, np.float32)
            np.testing.assert_array_equal(result, 0.125)

    def test_masks(self):
        bg, horse = g.regions()
        self.assertFalse(np.any(bg & horse))
        self.assertEqual(bg.sum(), 8190)
        groups = list(g.interventions(np.linspace(0,.2,g.N),15,17))
        for i in [2,6]:
            a, b = groups[i:i+2]
            self.assertEqual(a[1].sum(), b[1].sum())
            np.testing.assert_array_equal(a[2], b[2])
            self.assertFalse(((a[1]|b[1]) & a[2]).any())

    def test_swap_and_cfg(self):
        x = torch.ones(1,3,1,2)
        y = 3*x
        out = g.swap(x,y,torch.tensor([False,True,False]))
        torch.testing.assert_close(out[:,1],y[:,1])
        torch.testing.assert_close(out[:,0],x[:,0])
        torch.testing.assert_close(g.guided_error(5*x,6*x),torch.zeros(3))
        torch.testing.assert_close(g.relative(y,x),torch.full((3,),2.))

    def test_dense_loop(self):
        torch.set_num_threads(1)
        model = SimpleNamespace(blocks=[Block() for _ in range(30)],
                                norm_out=nn.Identity(),proj_out=Head())
        batch = SimpleNamespace(is_warmup=False,enable_teacache=False,enable_spectrum=False,
                                latents=torch.empty(1,1,21,60,104),num_inference_steps=50)
        ctx = SimpleNamespace(forward_batch=batch)
        region = np.arange(8)
        with tempfile.TemporaryDirectory() as root, patch.object(g,'N',8), \
                patch.object(g,'regions',return_value=(region<2,region>=6)), \
                torch.autocast('cpu', dtype=torch.bfloat16), \
                contextlib.redirect_stdout(io.StringIO()):
            p = g.Probe(root)
            for i in range(50):
                ctx.current_timestep = i
                t = torch.zeros(1,8,2)
                t[:,4:] = (i+1)/100
                def run():
                    x = torch.ones_like(t)
                    for block in model.blocks:
                        x = block(x,t)
                    return model.proj_out(model.norm_out(x))[0]
                for neg in [False,True]:
                    batch.is_cfg_negative = neg
                    torch.testing.assert_close(p.record(model,ctx,run),run())
            self.assertEqual(len(p.rows),8640)
            results = summarize(Path(root))
            self.assertEqual(len(results),48)
            for row in results:
                if row['source']=='horse_box':
                    self.assertGreater(row['opposite_rel'],0)
                if row['source']=='low_cfg':
                    self.assertEqual(row['attention_mae'],0)
                if row['source']=='high_cfg':
                    self.assertGreater(row['attention_mae'],0)

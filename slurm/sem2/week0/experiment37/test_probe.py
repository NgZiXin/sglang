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
        return g.attention(q,k,v)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = Attention()

    def forward(self, x, t):
        z = (x+t).unsqueeze(2).bfloat16()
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

    def test_matching(self):
        a = np.array([1,5,3,3,0])
        np.testing.assert_array_equal(g.rank(a),[1,4,2.5,2.5,0])
        np.testing.assert_array_equal(g.pick(-a,[1],2),[False,False,True,True,False])
        self.assertAlmostEqual(g.rho(g.rank(a),g.rank(-a)),-1.)

    def test_columns(self):
        q = torch.ones(1,70,2,1)
        k = torch.tensor([0.,1.,2.]).view(1,3,1,1).expand(-1,-1,2,-1)
        torch.testing.assert_close(g.incoming(q,k),torch.arange(3.).softmax(0))

    def test_maps(self):
        from summarize import heatmap
        self.assertEqual(heatmap(np.arange(32760)).count('<rect'),1560)

    def test_dense_loop(self):
        torch.set_num_threads(1)
        model = SimpleNamespace(blocks=[Block() for _ in range(30)],
                                norm_out=nn.Identity(),proj_out=Head())
        batch = SimpleNamespace(is_warmup=False,enable_teacache=False,enable_spectrum=False,
                                latents=torch.empty(1,1,21,60,104),num_inference_steps=50)
        ctx = SimpleNamespace(forward_batch=batch)
        with tempfile.TemporaryDirectory() as root, patch.object(g,'N',8), \
                patch.object(g,'QUERIES',2), \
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
            for i in (1,15,30):
                path = Path(root)/f'maps_layer{i}.npz'
                with np.load(path) as maps:
                    self.assertGreater(maps['history_cfg'].max(),0)
                    expanded = {k:np.resize(maps[k],32760) for k in maps.files}
                np.savez(path,**expanded)
            results = summarize(Path(root))
            self.assertEqual(len(results),48)
            self.assertTrue((Path(root)/'report.html').exists())
            self.assertEqual(len(p.correlations),1080)
            for row in results:
                if row['policy']=='history_cfg':
                    self.assertEqual(row['attention_mae'],0)
                if row['policy']=='large_old_v':
                    self.assertGreater(row['attention_mae'],0)

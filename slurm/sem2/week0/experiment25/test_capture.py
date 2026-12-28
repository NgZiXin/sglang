import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from torch import nn

from analyze import analyze, rho
from capture import Recorder


class Projection(nn.Module):
    def forward(self, x):
        return x, None


class Tests(unittest.TestCase):
    def test_dense(self):
        model = NS(blocks=[NS(norm1=nn.Identity()), nn.Identity()],
                   norm_out=nn.Identity(), proj_out=Projection())
        batch = NS(is_warmup=False, enable_teacache=False, enable_spectrum=False,
                   scheduler=NS(sigmas=torch.linspace(1., 0., 51)), latents=torch.empty(1,1,1,4,8))
        with tempfile.TemporaryDirectory() as folder:
            rec = Recorder(folder)
            for t in range(1, 51):
                ctx = NS(forward_batch=batch, current_timestep=t-1)
                for neg in (True, False):
                    batch.is_cfg_negative = neg
                    scale = torch.arange(1, 9).reshape(1, 8, 1).float()
                    x = (t + scale).expand(1, 8, 2).contiguous()
                    residual = scale*t*t*(1 if neg else 2)

                    def run():
                        h = model.blocks[-1](model.blocks[0].norm1(x) + residual)
                        return model.proj_out(model.norm_out(h))[0]

                    torch.testing.assert_close(rec.record(model, ctx, run), run())
            path = Path(folder) / "measurements.npz"
            with np.load(path) as z:
                self.assertEqual(z["signal"].shape, (185, 8))
                weights = np.arange(1, 9)
                for i, (step, lag) in enumerate(zip(z["step"], z["lag"])):
                    a = step - lag
                    np.testing.assert_allclose(z["signal"][i], lag)
                    np.testing.assert_allclose(z["truth"][i], 7*(step**2-a**2)*weights)
                    if a > lag:
                        np.testing.assert_allclose(z["history"][i], 7*(a**2-(a-lag)**2)*weights)
                    else:
                        self.assertTrue(np.isnan(z["history"][i]).all())
            result = analyze(path)
            self.assertEqual([r["steps"] for r in result if r["phase"]=="all"], [48,46,42,34])
            from xml.etree import ElementTree
            ElementTree.parse(path.parent / "refresh.svg")

    def test_distinct_directions(self):
        # Same fresh change and reuse error, different direction of the stale vector.
        rec = Recorder(".")
        rec.velocities.append(torch.zeros(1, 2, 2))
        fresh = torch.tensor([[[1.,0.],[1.,0.]]])
        stale = torch.tensor([[[0.,0.],[2.,0.]]])
        rec.pending = {b:(fresh,{1:stale}) for b in ("cond","uncond")}
        rec.advance(2)
        score, truth, _, change = rec.rows[0][2]
        torch.testing.assert_close(score, torch.tensor([0.,1.]))
        torch.testing.assert_close(truth, change)

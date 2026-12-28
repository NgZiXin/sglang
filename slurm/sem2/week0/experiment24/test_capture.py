import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from torch import nn

from analyze import analyze, rho
from capture import Recorder, motion


class Projection(nn.Module):
    def forward(self, x):
        return x, None


class Tests(unittest.TestCase):
    def test_motion(self):
        old = torch.tensor([[1., 0.]]).repeat(4, 1)
        delta = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., 0.]])
        _, v = motion(old + delta, old, old)
        torch.testing.assert_close(v["turn"][:3], torch.tensor([0., 1., 2.]))
        self.assertTrue(v["turn"][3].isnan())
        torch.testing.assert_close(v["second"], torch.tensor([0., 1., 1., .5]))
        x = np.array([1., 2., 2., 4.])
        self.assertAlmostEqual(rho(x, -x), -1.)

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
                self.assertEqual(z["mod_turn"].shape, (48, 8))
                np.testing.assert_allclose(z["mod_second"], 0)
                # Guided output at t is t + scale + 7*scale*t^2.
                weights = np.arange(1, 9)
                np.testing.assert_allclose(z["velocity_change"][0], 1 + 35*weights)
                np.testing.assert_allclose(z["previous_velocity_change"][0], 1 + 21*weights)
                np.testing.assert_allclose(z["cfg_mae"][0], 35*weights)
                np.testing.assert_allclose(z["previous_cfg_mae"][0], 21*weights)
            summary = analyze(path)
            self.assertEqual(len(summary), 84)
            self.assertAlmostEqual(summary[0]["rho"], 1.)
            self.assertAlmostEqual(summary[2]["rho"], -1.)

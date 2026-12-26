import json
from pathlib import Path
import tempfile
import unittest

import imageio.v2 as io
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from compare import CASES, compare, montage
from generate import diagnostics, write_csv
from input_cache import InputCache, TokenCache, INPUTS
from test_sparse import Tiny


class Mod(nn.Module):
    def forward(self, x, shift, scale):
        return F.layer_norm(x, (x.shape[-1],)) * (1+scale) + shift


class Model(Tiny):
    def __init__(self):
        super().__init__()
        self.blocks[0].norm1 = Mod()
        self.blocks[0].scale_shift_table = torch.zeros(1,6,4)

    def forward(self, x, temb, negative):
        idx = torch.arange(x.shape[1], dtype=x.dtype).view(-1, 1)
        for block in self.blocks:
            x = block(x, -1 if negative else 1, temb, (idx, -idx),
                      rope_cos_sin_cache=torch.cat((idx, -idx), 1))
        return self.proj_out(self.norm_out(x, 1, 3))[0]


def simulate(mode, samples, threshold=.1, warmup=2, tail=0, cls=InputCache):
    model = Model()
    steps = len(samples)
    state = cls(mode, torch.linspace(1, 0, steps), steps, threshold,
                warmup=warmup, tail=tail)
    outputs = []
    with state.install(model, lambda: branch):
        for x, shift in samples:
            temb = torch.zeros(1,6,4)
            temb[:,0] = shift
            for branch in ("cond", "uncond"):
                outputs.append(model(x, temb, branch == "uncond"))
    return state, torch.stack(outputs)


class Tests(unittest.TestCase):
    def test_modulation_only(self):
        x = torch.arange(24.).reshape(1,6,4)
        for mode in INPUTS:
            s, _ = simulate(mode, [(x,0), (x,0), (x,1)])
            self.assertEqual(s.active, 6 if mode == "modulated" else 0)

    def test_reset(self):
        x = torch.ones(1,6,4)
        samples = []
        for a,b in [(1,1),(1,1),(1.08,1.04),(1.02,1.08),(1.04,1.12)]:
            y = x.clone()
            y[:, :2] *= a
            y[:, 2:4] *= b
            samples.append((y,0))
        state, _ = simulate("raw", samples)
        self.assertEqual(state.refreshes.tolist(), [3,3,3,3,2,2])
        self.assertEqual(state.ages[-1].tolist(), [1,1,0,0,3,3])

    def test_direct_reference(self):
        x = torch.arange(24.).reshape(1,6,4)
        y = x.clone()
        y[:, :2] = -y[:, :2]
        state, _ = simulate("same_timestep", [(x,0),(x,0),(y,.3),(y,.5)])
        self.assertEqual([r["active"] for r in state.rows], [6,6,2,0])
        self.assertTrue(torch.equal(state.ref, y))

    def test_cfg_equivalence(self):
        samples = [(torch.ones(1,6,4)+.01*t,0) for t in range(20)]
        a,x = simulate("cfg_sigma", samples, cls=TokenCache)
        b,y = simulate("cfg_sigma", samples)
        self.assertTrue(torch.equal(x,y))
        self.assertEqual(a.rows,b.rows)

    def test_reports(self):
        torch.manual_seed(42)
        x = torch.randn(1,6,4)
        samples = [(x+torch.randn_like(x)*.025, i*.003) for i in range(50)]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for j,mode in enumerate(CASES):
                folder = root/mode
                folder.mkdir()
                if j:
                    s,_ = simulate(mode, samples, warmup=8, tail=2)
                    rows = s.rows
                    ages = torch.stack(s.ages).numpy()
                    self.assertTrue(np.array_equal((ages==0).sum(0), s.refreshes.numpy()))
                else:
                    ages = np.zeros((50,6), np.int16)
                    rows = [dict(step=i+1, active=6) for i in range(50)]
                stats = diagnostics(folder, rows, ages, (1,2,3))
                self.assertTrue((folder/"heatmap.png").exists())
                write_csv(folder/"activity.csv", rows)
                stats.update(mode=mode, steps=50, tokens=6, warmup=8, tail=2,
                             max_age=10, active_fraction=float((ages==0).mean()), latent_rel_l1=0.)
                (folder/"metrics.json").write_text(json.dumps(stats))
                perf = [dict(step=i, duration_ms=1) for i in range(50)]
                (folder/"perf.json").write_text(json.dumps(dict(denoise_steps_ms=perf)))
                with io.get_writer(str(folder/"video.mp4"), fps=16) as w:
                    for i in range(81):
                        w.append_data(np.full((32,48,3), 30*j+i, np.uint8))
            self.assertEqual(len(compare(root)),6)
            montage(root)
            with io.get_reader(str(root/"comparison.mp4"), "ffmpeg") as reader:
                self.assertEqual(sum(1 for _ in reader),81)


if __name__ == "__main__":
    unittest.main()

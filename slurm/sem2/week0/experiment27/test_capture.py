import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from torch import nn

from analyze import HERE, Replay, cost, main
from capture import Recorder


class Head(nn.Module):
    def forward(self, x):
        return x, None


class Tests(unittest.TestCase):
    def test_dense_and_report(self):
        with (HERE.parent / "experiment26/schedule.txt").open() as fp:
            sigma = torch.tensor([int(r["timestep"]) for r in csv.DictReader(fp)]) / 1000.
        # Keep integer timestep conversion stable after float32 rounding.
        sigma += 0.0001
        model = NS(blocks=[nn.Identity(), nn.Identity()], norm_out=nn.Identity(), proj_out=Head())
        batch = NS(is_warmup=False, enable_teacache=False, enable_spectrum=False,
                   scheduler=NS(sigmas=sigma), latents=torch.zeros(1,1,1,4,8))
        scale = torch.arange(1,9).reshape(1,8,1) * torch.tensor([.001, -.003])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rec = Recorder(root)
            for step in range(1,51):
                ctx = NS(current_timestep=step-1, forward_batch=batch)
                x = scale*(step+2)
                for neg in (True,False):
                    batch.is_cfg_negative = neg
                    residual = scale * step * (1 if neg else 2)

                    def run():
                        h = model.blocks[1](model.blocks[0](x) + residual)
                        return model.proj_out(model.norm_out(h))[0]

                    torch.testing.assert_close(rec.record(model, ctx, run), x + residual)
            db = Replay(root / "measurements.npz")
            factor = scale.abs().mean(-1).numpy()
            t,a = np.tril_indices(50,-1)
            np.testing.assert_allclose(db.e, (t-a)[:,None]*7*factor, atol=3e-6)
            np.testing.assert_allclose(db.mag, (8*np.arange(1,51)[:,None]+2)*factor, atol=3e-6)
            with (HERE.parent / "experiment12/prompts.tsv").open() as fp:
                prompts = dict(csv.reader(fp, delimiter="\t"))
            with np.load(root / "measurements.npz") as z:
                data = dict(z)
            for case in ("harp", "street"):
                (root / case).mkdir()
                np.savez(root / case / "measurements.npz", **dict(data, prompt=prompts[case], seed=42))
            main(root)
            for name,n in (("summary",12),("steps",528)):
                with (root / (name+".csv")).open() as fp:
                    self.assertEqual(len(list(csv.DictReader(fp))),n)

    def test_decision_uses_last_refresh_only(self):
        db = Replay.__new__(Replay)
        db.s = np.arange(50,0,-1,dtype=float)
        db.e = np.ones((1225,2))
        db.mag = np.ones((50,2))
        db.mag[3] = [1., 4.]
        db.factor = np.ones(44)
        db.ids = np.arange(2)
        old = db.run(True, .6)
        np.testing.assert_equal(old[:3,0], [.5,.5,1.])
        db.mag[4:6,1] = .001
        np.testing.assert_equal(db.run(True,.6)[:,0], old[:,0])
        self.assertEqual(cost(db.run(False,.6)), 1.)

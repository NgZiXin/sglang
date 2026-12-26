import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from capture import Recorder, relative
from study import SIGNALS, TOLS, expected_keys, validate, write
from analyze import rolling, analyze


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.Identity()

    def forward(self,x,delta):
        return self.norm1(x)+delta


class Head(nn.Module):
    def forward(self,x):
        return x,None


class Tests(unittest.TestCase):
    def test_global_ratio(self):
        old = torch.tensor([[[1.],[9.]]])
        self.assertAlmostEqual(relative(old+1,old).item(),.2)

    def test_dense(self):
        model = SimpleNamespace(blocks=[Block() for _ in range(30)],norm_out=nn.Identity(),proj_out=Head())
        batch = SimpleNamespace(is_warmup=False,enable_teacache=False,enable_spectrum=False,
                                scheduler=SimpleNamespace(sigmas=torch.linspace(1,0,51)))
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(tmp)
            scale = torch.arange(1,9,dtype=torch.float64).reshape(1,8,1)/10000
            for t in range(1,51):
                for neg in (True,False):
                    batch.is_cfg_negative = neg
                    ctx = SimpleNamespace(forward_batch=batch,current_timestep=t-1)
                    x = scale*(t+1)
                    delta = t*(1 if neg else 2)*scale
                    def run():
                        h = x
                        for b in model.blocks:
                            h = b(h,delta)
                        return model.proj_out(model.norm_out(h))[0]
                    out = rec.record(model,ctx,run)
                    torch.testing.assert_close(out,x+30*delta)
            with (Path(tmp)/"budgets.csv").open() as f:
                rows = list(csv.DictReader(f))
            validate(rows)
            self.assertEqual(len(rows),len(expected_keys()))
            for r in rows:
                t,tol = int(r["step"]),float(r["tolerance"])
                error = 30*7*scale.flatten()
                self.assertAlmostEqual(float(r["oracle"]),(error>tol).double().mean().item())
                self.assertAlmostEqual(float(r["error_mae"]),error.mean().item(),places=5)
                self.assertAlmostEqual(float(r["hist_mean"]),error.mean().item(),places=5)
                self.assertAlmostEqual(float(r["f4"]),1/(t-1),places=5)
                self.assertAlmostEqual(float(r["mod"]),1/t,places=5)
            self.assertFalse(model.blocks[0].norm1._forward_hooks)
            self.assertFalse(list(Path(tmp).glob("*.npz")))

    def test_no_leakage(self):
        rng = np.random.default_rng(64)
        data = {k:rng.random(46) for k in (*SIGNALS,"oracle")}
        before = rolling(data,15)
        data["oracle"][15:] = 1.
        for key in SIGNALS:
            data[key][16:] = 10
        self.assertEqual(before,rolling(data,15))

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"horse").mkdir()
            rows = []
            for tol,t in sorted(expected_keys()):
                row = {s:.01*t for s in SIGNALS}
                row.update(step=t,tolerance=tol,oracle=t/100)
                rows.append(row)
            write(root/"horse/budgets.csv",rows)
            result = analyze(root)
            self.assertEqual(len(result),len(TOLS)*11)
            self.assertNotIn("__DATA__",(root/"budget.html").read_text(encoding="utf-8"))
            with self.assertRaises(ValueError):
                validate(rows[:-1])


if __name__=="__main__":
    unittest.main()

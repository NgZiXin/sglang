import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from capture import Recorder
from replay import Archive, selection, evaluate
from analyze import analyze, fit, summarize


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
    def test_dense(self):
        model = SimpleNamespace(blocks=[Block() for _ in range(30)],norm_out=nn.Identity(),proj_out=Head())
        batch = SimpleNamespace(latents=torch.zeros(1,1,1,4,8),is_warmup=False,enable_teacache=False,enable_spectrum=False,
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
            path = Path(tmp)/"measurements.npz"
            db = Archive(path)
            self.assertEqual(db.error.shape,(1225,8))
            self.assertEqual(db.grid,(1,2,4))
            for t in range(2,51):
                for a in range(1,t):
                    error,delta,norm = db.pair(t,a)
                    expected = 30*7*(t-a)*scale.flatten().numpy()
                    np.testing.assert_allclose(error,expected,atol=3e-6)
                    np.testing.assert_allclose(delta/norm,(t-a)/a,rtol=1e-5)
            for t,a,h,pair in db.fixed(1):
                row = evaluate(t,a,h,pair,.10)
                self.assertAlmostEqual(row["oracle"],.5)
                self.assertAlmostEqual(row["f4_global"],1/(t-1),places=5)
                np.testing.assert_allclose(h,pair[0],atol=5e-6)
            t,a,h,pair = next(db.fixed(7,3))
            self.assertEqual((t,a),(11,4))
            np.testing.assert_allclose(h,pair[0],atol=5e-6)
            rows = analyze(path,intervals=[1,2,7,46])
            self.assertEqual(len(rows),10)
            with (path.parent/"analysis"/"steps.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),46+45+40+1+46)
            self.assertFalse(model.blocks[0]._forward_pre_hooks)

    def test_async(self):
        db = Archive.__new__(Archive)
        db.n,db.steps = 4,50
        db.tokens = np.arange(4)
        db.sigma = np.arange(50,0,-1,dtype=float)
        db.error = np.zeros((1225,4))
        db.delta = np.ones_like(db.error)
        db.norm = np.ones((50,4))
        db.error[0] = [1,1,.4,0]
        db.error[db.index(3,2)] = [0,0,999,999]
        db.error[db.index(4,2)] = [0,0,.1,.1]
        rows = list(db.asynchronous(.7))
        self.assertEqual(len(rows),46)
        self.assertEqual(rows[0][-1].tolist(),[True,True,False,False])
        self.assertEqual(rows[1][1].tolist(),[3,3,2,2])
        self.assertEqual(rows[1][-1].tolist(),[False,False,True,True])
        np.testing.assert_allclose(rows[2][2],[0,0,.05,.05])
        db.error[db.index(3,2),2:] = 0
        other = list(db.asynchronous(.7))
        self.assertTrue(all(np.array_equal(a[-1],b[-1]) for a,b in zip(rows,other)))
        self.assertTrue(all((r[1]==2).all() for r in db.asynchronous(1e6)))

    def test_tie_handling(self):
        err = np.array([0.,1.,0.,1.])
        self.assertEqual(selection(np.ones(4),err,err>0),(.5,.5))
        self.assertEqual(selection(err,err,err>0),(1.,1.))
        self.assertTrue(np.isnan(selection(err,err,err>1)[0]))

    def test_common_window(self):
        x = np.ones(4)
        for gap in (1,4,10):
            rows = [evaluate(t,t-gap,x,(x,x,x),.1) for t in range(2+gap,49)]
            common = summarize(rows,12)[1]
            self.assertEqual((common["steps"],common["fit_steps"]),(37,29))

    def test_rolling_fit(self):
        x = np.linspace(0,1,9)[:,None]
        self.assertGreater(fit(x,x[:-1,0]),.95)
        self.assertAlmostEqual(fit(np.ones_like(x),x[:-1,0]),x[:-1,0].mean())


if __name__=="__main__":
    unittest.main()

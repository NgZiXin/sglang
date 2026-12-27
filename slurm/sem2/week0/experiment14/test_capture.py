import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
from torch import nn

from capture import Recorder, probe, guided_error
from analyze import analyze, metrics


class Norm(nn.Module):
    def forward(self, x, shift, scale):
        return x.tanh()*scale + shift


class Projection(nn.Module):
    def forward(self, x):
        return x*2, None


class Tests(unittest.TestCase):
    def test_linear_rate(self):
        x = torch.ones(1,4,2)
        r = x*3
        y,h,b,c = probe(lambda z:2*z,x,2*(x+r+4), (x,x+r,r-2), torch.tensor(2.))
        for pred in (h*2,b,c):
            torch.testing.assert_close(pred,y)
        torch.testing.assert_close(guided_error(x,1.2*x,6.),torch.zeros(4))
        self.assertEqual(metrics(np.array([1.,2.]),np.array([1.,2.]),1,.1)["remaining"],.5)

    def test_dense_capture(self):
        model = NS(blocks=[nn.Identity(),nn.Identity()],norm_out=Norm(),proj_out=Projection())
        sigma = torch.linspace(1.,0.,51)**2
        batch = NS(is_warmup=False,enable_teacache=False,enable_spectrum=False,
                   scheduler=NS(sigmas=sigma),latents=torch.empty(1,1,1,4,8))
        x0 = torch.arange(8).reshape(1,8,1)/10
        with tempfile.TemporaryDirectory() as folder:
            rec = Recorder(folder)
            for t in range(1,51):
                ctx = NS(forward_batch=batch,current_timestep=t-1)
                scale = torch.full((1,1,1),1+t/100)
                for neg in (False,True):
                    batch.is_cfg_negative=neg
                    x = x0+t*.002
                    r = x0*t*(.01 if neg else .05)
                    def run():
                        h = model.blocks[-1](model.blocks[0](x)+r)
                        return model.proj_out(model.norm_out(h,scale,scale))[0]
                    torch.testing.assert_close(rec.record(model,ctx,run),run())
            path = Path(folder)/"measurements.npz"
            self.assertEqual(len(analyze(path)),56)
            with np.load(path) as z:
                def row(t,g):
                    return np.flatnonzero((z["step"]==t)&(z["gap"]==g))[0]
                for key in ("truth","A","head_only","B","C"):
                    np.testing.assert_allclose(z[key][row(3,0)],z[key][row(3,1)])
                for t in range(4,49):
                    ratio = (sigma[t-2]-sigma[t-1])/(sigma[t-3]-sigma[t-2])
                    np.testing.assert_allclose(z["A"][row(t,1)],
                        z["truth"][row(t-1,1)]*float(ratio),rtol=1e-5)
                # Fixed gap 8 still references step 2 after async updates.
                ratio = (sigma[1]-sigma[9])/(sigma[1]-sigma[2])
                np.testing.assert_allclose(z["A"][row(10,8)],
                    z["A"][row(3,1)]*float(ratio),rtol=1e-5)
                self.assertGreater(np.abs(z["B"]-z["C"]).max(),0)
                self.assertGreater(np.abs(z["A"]-z["head_only"]).max(),0)
                # Independent scalar replay using only saved async truth.
                previous = np.ones(8,dtype=int)
                last = previous+1
                err = z["A"][row(3,0)]*float((sigma[0]-sigma[1])/(sigma[1]-sigma[2]))
                s = sigma.numpy()
                for t in range(3,49):
                    i = row(t,0)
                    expected = err*((s[last-1]-s[t-1])/(s[previous-1]-s[last-1]))
                    np.testing.assert_allclose(z["A"][i],expected,rtol=1e-5)
                    mask = expected>float(z["threshold"])
                    if mask.sum()==1:
                        mask[(mask.argmax()+1)%8]=True
                    previous[mask]=last[mask]
                    last[mask]=t
                    err[mask]=z["truth"][i,mask]

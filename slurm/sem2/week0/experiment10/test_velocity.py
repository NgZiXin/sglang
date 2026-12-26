import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import imageio.v2 as io
import numpy as np
import torch

from compare import CASES
from generate import diagnostics, write_csv
from signals import report
from sweep import sweep
from velocity import VelocityCache, TokenCache, velocity_change, VELOCITY
from test_sparse import Tiny


def simulate(mode, threshold, cls=VelocityCache):
    model = Tiny()
    opts = dict(max_age=51) if cls is TokenCache else {}
    state = cls(mode,torch.linspace(1.,0.,51)**2,50,threshold,warmup=2,tail=2,**opts)
    outputs = []
    with state.install(model,lambda: branch):
        for t in range(50):
            x = torch.arange(12.).reshape(1,6,2)/10 + .01*t
            for branch in ("cond","uncond"):
                outputs.append(model(x,branch=="uncond"))
    return state,torch.stack(outputs)


class Tests(unittest.TestCase):
    def test_relative(self):
        a,r = velocity_change(torch.tensor([[[4.,-2.]]]),torch.tensor([[[1.,-2.]]]))
        self.assertEqual(a.item(),1.5)
        self.assertEqual(r.item(),.5)

    def test_asynchronous(self):
        for mode in VELOCITY:
            s = VelocityCache(mode,torch.tensor([1.,.95,.8,.6,.5,.4,.3]),7,.15,warmup=2,tail=2)
            for t in range(4):
                s.select(torch.ones(1,4,1))
                if t == 2:
                    self.assertEqual(s.ids.tolist(),[0,1])
                if t == 3:
                    self.assertEqual(s.ids.tolist(),[2,3])
                y = torch.ones(1,4,1)
                if t:
                    y[:,:2] = 2.
                    y[:,2:] = (1.04 if mode.endswith("sigma") else 1.1) if t==1 else 1.3
                # CFG with scale 6 recovers y from positive y/6 and negative 0.
                for branch in ("cond","uncond"):
                    s.branch = branch
                    s.change = s.probe = None
                    s.projected(None,(),(y/6 if branch=="cond" else torch.zeros_like(y),))
            delta = .26 if mode.endswith("sigma") else .2
            if mode.startswith("rel"):
                delta /= 1.3
            elapsed = 2 if mode.endswith("step") else .35
            self.assertAlmostEqual(s.rate[2].item(),delta/elapsed,places=5)
            self.assertEqual(s.last.tolist(),[2,2,3,3])

    def test_no_expiry(self):
        for mode in CASES[1:]:
            s,_ = simulate(mode,1e10)
            self.assertEqual(s.ages[47].tolist(),[46]*6)
            self.assertEqual(s.refreshes.tolist(),[4]*6)

    def test_control_probe(self):
        a,x = simulate("cfg_sigma",1e10,TokenCache)
        b,y = simulate("cfg_sigma",1e10)
        self.assertTrue(torch.equal(x,y))
        self.assertEqual(a.rows,b.rows)
        p,out = simulate("probe",0.)
        self.assertEqual(len(p.samples),49)
        guided = out[1::2]+6*(out[::2]-out[1::2])
        torch.testing.assert_close(torch.stack(p.samples)[:,1],guided.diff(dim=0).abs().mean(-1)[:,0])
        tables = {}
        report(Path("."),torch.stack(p.samples).numpy(),p.sigma.numpy(),
               {m:.1 for m in CASES[1:]},lambda path,rows: tables.update({path.name:rows}))
        rows = tables["signal_steps.csv"]
        self.assertEqual(len(rows),46*5)
        self.assertEqual((rows[0]["step"],rows[-1]["step"]),(3,48))
        self.assertEqual(rows[0]["agreement_cfg"],1.)

    def test_future_independence(self):
        samples = np.random.default_rng(1).random((49,3,16))
        def first():
            tables = {}
            report(Path("."), samples, np.linspace(1,0,50), {m:.5 for m in CASES[1:]},
                   lambda path,rows: tables.update({path.name:rows}))
            return [r["fraction"] for r in tables["signal_steps.csv"][:5]]
        before = first()
        samples[1:] = 0
        self.assertEqual(before,first())

    def test_launch(self):
        import sweep as driver
        with patch("sweep.subprocess.run") as run, tempfile.TemporaryDirectory() as tmp:
            driver.launch(Path(tmp),"rel_sigma",2,.123,Path(tmp)/"ref.npy")
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["WARMUP"],"2")
            self.assertEqual(env["TAIL"],"2")
            self.assertTrue(Path(run.call_args.args[0][1]).exists())

    def test_suite(self):
        calls = []
        def fake(folder,mode,w,threshold,ref):
            calls.append((mode,threshold))
            j = CASES.index(mode)
            ages = np.zeros((50,6),np.int16)
            if j:
                for i in range(2,48):
                    ages[i] = ages[i-1]+1
                    ages[i,:2] = 0
                ages[47,:] = 0
            rows = [dict(step=i+1,active=int((a==0).sum())) for i,a in enumerate(ages)]
            stats = diagnostics(folder,rows,ages,(1,2,3))
            for row in rows:
                row["active"] *= 5460
            write_csv(folder/"activity.csv",rows)
            stats.update(mode=mode,steps=50,tokens=32760,warmup=w,tail=2,max_age=None,
                         threshold=threshold,active_fraction=float((ages==0).mean()),latent_rel_l1=0.)
            (folder/"metrics.json").write_text(json.dumps(stats))
            perf = [dict(step=i,duration_ms=1) for i in range(50)]
            (folder/"perf.json").write_text(json.dumps(dict(denoise_steps_ms=perf)))
            with io.get_writer(str(folder/"video.mp4"),fps=16) as writer:
                for i in range(81):
                    writer.append_data(np.full((32,48,3),30*j+i,np.uint8))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sweep(root,root/"ref.npy",fake)
            self.assertEqual(calls, [(m,0. if m=="dense" else .158489) for m in CASES])
            self.assertFalse((root/"trials").exists())
            self.assertFalse((root/"probe").exists())
            self.assertEqual(len((root/"summary.csv").read_text().splitlines()),7)
            with io.get_reader(str(root/"comparison.mp4"),"ffmpeg") as reader:
                self.assertEqual(sum(1 for _ in reader),81)


if __name__ == "__main__":
    unittest.main()

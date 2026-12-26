import csv
import json
from pathlib import Path
import tempfile
import unittest

import imageio.v2 as io
import numpy as np
import torch
from torch import nn

from compare import CASES, compare, montage
from generate import diagnostics, write_csv
from sem_cache import SemCache, TokenCache, semantic_score, motion_gate, motion_scores
from test_sparse import Tiny, Block


class Layer(Block):
    def __init__(self):
        super().__init__()
        self.attn2 = nn.Identity()

    def forward(self, x, context, temb, freqs, rope_cos_sin_cache=None):
        y = super().forward(x, context, temb, freqs, rope_cos_sin_cache)
        return .5*x + .5*self.attn2(y)


class Model(Tiny):
    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Identity()
        self.blocks = nn.ModuleList([Layer() for _ in range(30)])

    def forward(self, latent, negative):
        x = self.patch_embedding(latent).flatten(2).transpose(1,2)
        return super().forward(x, negative)


def simulate(mode, cls=SemCache):
    net = Model()
    opts = dict(max_age=51) if cls is TokenCache else {}
    state = cls(mode, torch.linspace(1., 0., 51), 50, .158489, warmup=2, tail=2, **opts)
    outputs = []
    with state.install(net, lambda: branch):
        for t in range(50):
            latent = torch.tensor([1.,1.,1.,-1.,-1.,-1.]).view(1,1,6,1,1).repeat(1,2,1,1,2)
            latent = latent * (1+t*.01)
            for branch in ("cond","uncond"):
                outputs.append(net(latent, branch=="uncond"))
    assert not net.patch_embedding._forward_pre_hooks and not net.blocks[0].attn2._forward_hooks
    return state, torch.stack(outputs)


class Tests(unittest.TestCase):
    def test_equations(self):
        x = torch.tensor([1.,0.])
        self.assertTrue(torch.allclose(semantic_score(x,-x),torch.tensor([0.,1.,.8])))
        self.assertAlmostEqual(float(semantic_score(x,2*x)[0]), np.tanh(1.), places=6)
        f = torch.tensor([1.,1.,2.,-2.]).view(1,1,4,1,1)
        scores = motion_scores(f)
        torch.testing.assert_close(scores, torch.tensor([0.,0.,1/3,1.]))
        self.assertEqual(motion_gate(scores,.2)[0].tolist(),[False,False,False,True])
        self.assertFalse(motion_gate(motion_scores(torch.zeros_like(f)),.2)[0].any())

    def test_control(self):
        a,x = simulate("cfg_sigma",TokenCache)
        b,y = simulate("cfg_sigma")
        self.assertTrue(torch.equal(x,y))
        self.assertEqual(a.rows,b.rows)

    def test_temporal(self):
        state,_ = simulate("motion")
        self.assertEqual(state.ages[2].tolist(), [1]*6+[0,0]+[1]*4)
        self.assertEqual(state.ages[47].tolist(), [46]*6+[0,0]+[46]*4)
        self.assertEqual(len(state.motion_log),46)
        self.assertEqual(state.rows[8]["active"],2)

    def test_semantics(self):
        s,_ = simulate("cfg_both")
        self.assertEqual([i for i,_ in s.samples], [r["step"] for r in s.rows if r["active"]==12 and r["step"]>1])
        self.assertEqual([i for i,_,_ in s.threshold_log], list(range(3,49)))
        self.assertAlmostEqual(float(s.threshold_log[0][2]), .158489*.5, places=6)
        self.assertEqual(len(s.motion_log),46)

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for j,mode in enumerate(CASES):
                folder = root/mode
                folder.mkdir()
                if j:
                    s,_ = simulate(mode)
                    rows = s.rows
                    ages = torch.stack(s.ages).numpy()
                    self.assertTrue(np.array_equal((ages==0).sum(0),s.refreshes.numpy()))
                    s.report(folder,write_csv)
                    if s.use_motion:
                        with (folder/"motion.csv").open() as f:
                            self.assertEqual(len(list(csv.DictReader(f))),276)
                    if s.use_psa:
                        self.assertTrue((folder/"thresholds.csv").exists())
                else:
                    ages = np.zeros((50,12),np.int16)
                    rows = [dict(step=i+1,active=12) for i in range(50)]
                stats = diagnostics(folder,rows,ages,(6,1,2))
                write_csv(folder/"activity.csv",rows)
                stats.update(mode=mode,steps=50,tokens=12,warmup=2,tail=2,max_age=None,
                             active_fraction=float((ages==0).mean()),latent_rel_l1=0.)
                (folder/"metrics.json").write_text(json.dumps(stats))
                perf = [dict(step=i,duration_ms=1) for i in range(50)]
                (folder/"perf.json").write_text(json.dumps(dict(denoise_steps_ms=perf)))
                with io.get_writer(str(folder/"video.mp4"),fps=16) as w:
                    for i in range(81):
                        w.append_data(np.full((32,48,3),30*j+i,np.uint8))
            self.assertEqual(len(compare(root)),6)
            montage(root)
            with io.get_reader(str(root/"comparison.mp4"),"ffmpeg") as reader:
                self.assertEqual(sum(1 for _ in reader),81)


if __name__ == "__main__":
    unittest.main()

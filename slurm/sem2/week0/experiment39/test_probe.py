import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import generate as g
from summarize import summarize


class Projection(nn.Module):
    def forward(self,x):
        return x.bfloat16(),None


class Attention(nn.Module):
    def forward(self,q,k,v):
        return g.attention(q,k,v)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1=Attention()
        self.scale_shift_table=torch.zeros(1,6,2)
        self.tp_rmsnorm=False
        self.local_num_heads,self.dim_head=1,2
        self.to_k,self.to_v=Projection(),Projection()
        self.norm_k=None

    def norm1(self,x,shift,scale):
        return x*(1+scale)+shift

    def forward(self,x,context,time,freqs,rope_cos_sin_cache=None):
        h=self.norm1(x,time[:,0:1],time[:,1:2]).bfloat16().unsqueeze(2)
        a=self.attn1(h,h,h)
        return x+0.02*(a.flatten(2).float()+context+time[:,2:3])


class TestProbe(unittest.TestCase):
    def test_partition(self):
        s,q,c=g.partition(32760,512,512)
        self.assertEqual(len(np.unique(np.concatenate([s,q,c]))),8190+1024)

    def test_known_effects(self):
        a=torch.ones(1,8,1,2)
        for b,c,d,fraction in [(2,1,2,1),(1,2,2,0),(2,4,5,.25),(1,1,3,.5)]:
            values=dict(zip(g.EFFECT_KEYS,g.effects(a,b*a,c*a,d*a)))
            self.assertAlmostEqual(float(values['time_share']),fraction)
            self.assertAlmostEqual(float(values['shared_energy']),1.)
        varied=a.clone()
        varied[:,::2]+=1
        varied[:,1::2]-=1
        self.assertEqual(float(g.effects(a,a,varied,varied)[7]),0.)

    @patch.object(g,'rotated_keys',side_effect=lambda k,rope:k)
    def test_full_run(self,rotate):
        torch.set_num_threads(1)
        n=24
        model=SimpleNamespace(blocks=[Block() for _ in range(g.LAYERS)])
        batch=SimpleNamespace(is_warmup=False,enable_teacache=False,enable_spectrum=False,
                              num_inference_steps=50,latents=torch.empty(1,1,21,60,104))
        ctx=SimpleNamespace(forward_batch=batch)
        with tempfile.TemporaryDirectory() as root, patch.object(g,'N',n), \
                patch.object(g,'QUERIES',4), patch.object(g,'SAMPLES',(1,2,4,8)), \
                contextlib.redirect_stdout(io.StringIO()):
            p=g.Probe(root)
            for t in range(50):
                ctx.current_timestep=t
                for neg in (False,True):
                    batch.is_cfg_negative=neg
                    def run():
                        x=torch.arange(2*n).view(1,n,2)/100+t*.006
                        context=torch.tensor([-0.1 if neg else 0.1])
                        time=torch.full((1,6,2),t*.003)
                        pos=torch.zeros(n,1)
                        for block in model.blocks:
                            x=block(x,context,time,(pos,pos),rope_cos_sin_cache=torch.cat([pos,pos],1))
                        return x
                    torch.testing.assert_close(p.record(model,ctx,run),run())
            self.assertEqual(len(p.effects),4320)
            self.assertEqual(len(p.rows),10800)
            self.assertTrue(rotate.called)
            summary,causes=summarize(Path(root))
            self.assertEqual(len(summary),60)
            self.assertEqual(len(causes),24)
            self.assertTrue((Path(root)/'report.html').exists())
            drift={(r['layer'],r['scope']):r['after_time'] for r in p.effects
                   if r['branch']=='cond' and r['anchor']==15 and r['gap']==4 and r['feature']=='K'}
            self.assertEqual(drift[1,'local'],drift[1,'stack'])
            self.assertNotEqual(drift[30,'local'],drift[30,'stack'])
            self.assertTrue(all(not b.attn1._forward_pre_hooks and not b._forward_pre_hooks
                                for b in model.blocks))

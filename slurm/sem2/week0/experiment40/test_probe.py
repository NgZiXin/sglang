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


class AddNorm(nn.Module):
    def forward(self,h,x,gate,shift,scale):
        y=h+x*gate
        return y*(1+scale)+shift,y


class MulAdd(nn.Module):
    def forward(self,x,g,h):
        return h+x*g


class Cross(nn.Module):
    def forward(self,x,context,context_lens):
        return x*.013+context*.01


class FFN(nn.Module):
    def forward(self,x):
        return .008*x.square()


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1=Attention()
        self.scale_shift_table=torch.zeros(1,6,2)
        self.tp_rmsnorm=False
        self.local_num_heads,self.dim_head=1,2
        self.to_k,self.to_v=Projection(),Projection()
        self.norm_k=None
        self.attn2=Cross()
        self.ffn=FFN()
        self.mlp_residual=MulAdd()
        self.self_attn_residual_norm=AddNorm()
        self.cross_attn_residual_norm=AddNorm()

    def norm1(self,x,shift,scale):
        return x*(1+scale)+shift

    def forward(self,x,context,time,freqs,rope_cos_sin_cache=None):
        h=self.norm1(x,time[:,0:1],time[:,1:2]).bfloat16().unsqueeze(2)
        a=self.attn1(h,h,h).flatten(2).float()*.02
        norm,x=self.self_attn_residual_norm(x,a,time[:,2:3],0,0)
        ca=self.attn2(norm,context=context,context_lens=None)
        norm,x=self.cross_attn_residual_norm(x,ca,1,time[:,3:4],time[:,4:5])
        return self.mlp_residual(self.ffn(norm),time[:,5:6],x)


class TestProbe(unittest.TestCase):
    def test_partition(self):
        s,q=g.partition(32760,512)
        self.assertEqual(len(np.unique(np.concatenate([s,q]))),8190+512)

    def test_gate_only(self):
        one=torch.ones(1,3,2)
        old=(one,one,one,one,one)
        new=(one,one*2,one,one,one*3)
        pairs=dict(zip(g.COMPONENTS,g.component_pairs(one,one,one*7,new,one,one,one*4,old)))
        for name in ('sa_raw','cross','ffn_raw','sa_regated','ffn_regated'):
            torch.testing.assert_close(*pairs[name])
        share=sum(float(g.compare(*pairs[n],one*3,True)[0][3]) for n in
                  ('sa_gated','cross','ffn_gated'))
        self.assertAlmostEqual(share,1.,places=5)

    @patch.object(g,'rotated_keys',side_effect=lambda k,rope:k)
    def test_full_run(self,rotate):
        torch.set_num_threads(1)
        n=24
        model=SimpleNamespace(blocks=[Block() for _ in range(g.LAYERS)])
        batch=SimpleNamespace(is_warmup=False,enable_teacache=False,enable_spectrum=False,
                              num_inference_steps=50,latents=torch.empty(1,1,21,60,104))
        ctx=SimpleNamespace(forward_batch=batch)
        with tempfile.TemporaryDirectory() as root, patch.object(g,'N',n), \
                patch.object(g,'QUERIES',4), \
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
            self.assertTrue(rotate.called)
            self.assertEqual(len(p.components),10800)
            self.assertEqual(len(p.rows),9720)
            summary,causes=summarize(Path(root))
            self.assertEqual(len(summary),54)
            self.assertEqual(len(causes),60)
            self.assertTrue((Path(root)/'report.html').exists())
            self.assertEqual(len(list(Path(root).glob('drift_*.npz'))),36)
            self.assertFalse(p.history)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks
                                for b in model.blocks for m in b.modules()))
            for r in p.rows:
                if r['layer']==1 and r['policy'] not in ('stale_kv','cached_hidden'):
                    self.assertLess(r['attention_rel'],1e-5)
            self.assertGreater(summary[4,'stale_kv']['attention_rel'],0)
            self.assertNotEqual(summary[4,'refresh_both']['terminal_rel'],
                                summary[4,'current_gates']['terminal_rel'])

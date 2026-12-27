import unittest
import torch
from torch import nn
from hybrid import HybridCache, groups, redistribute
from test_f4 import Tiny


class Norm(nn.Module):
    def forward(self,x,shift,scale):
        return x*scale+shift


class Project(nn.Module):
    def forward(self,x):
        return 2*x,None


class Tests(unittest.TestCase):
    def test_regions(self):
        g=groups((21,30,52),(3,5,4),"cpu")
        self.assertEqual(g.shape,(546,60))
        self.assertEqual(g[0,20].item(),1560)
        mask=torch.zeros(32760,dtype=torch.bool)
        mask[g[:3,0]]=True
        out=redistribute(mask,torch.arange(32760),g)
        self.assertEqual(out.nonzero().flatten().tolist(),g[:3,-1].tolist())
        self.assertTrue(torch.equal(mask[g].sum(1),out[g].sum(1)))

    def test_cache(self):
        for mode in ("token_f4","global_cfg","region_cfg"):
            net=Tiny()
            net.norm_out=Norm()
            net.proj_out=Project()
            x=torch.linspace(-.1,.1,240).reshape(1,120,2)
            cache=HybridCache(mode,16,.129405727,(3,5,8),torch.linspace(1,0,17))
            with cache.install(net,lambda:branch):
                for t in range(16):
                    shift=torch.full_like(x,.1)
                    if t==2:
                        shift[:,0]=.4
                    if t==3:
                        shift[:,:10]=.4
                    for branch in ("cond","uncond"):
                        y=net(x+t*.001,shift,branch)
                        out=net.proj_out(net.norm_out(y,1.,2.))[0]
                        self.assertEqual(out.shape,x.shape)
                        self.assertTrue(torch.isfinite(out).all())
                    if t==1 and mode!="token_f4":
                        self.assertGreater(cache.rate.sum().item(),0)
                    if t==2:
                        self.assertEqual(cache.active,1)
                    if t==13:
                        self.assertLess(cache.active,120)
                        self.assertEqual(cache.last.min().item(),1)
            self.assertEqual([r["step"] for r in cache.rows if r["forced"]],[1,2,15,16])
            self.assertFalse(net.proj_out._forward_hooks)
            self.assertIsNone(cache.max_age)

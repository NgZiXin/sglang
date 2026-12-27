import unittest
import torch
from budget import refresh_fraction
from global_f4 import GlobalF4Cache
from test_hybrid import Norm, Project
from test_f4 import Tiny


class Tests(unittest.TestCase):
    def test_conversion(self):
        self.assertEqual(refresh_fraction(0.,3.),0.)
        self.assertAlmostEqual(refresh_fraction(.1,3.),.3)
        self.assertAlmostEqual(refresh_fraction(.2,3.),.6)
        self.assertEqual(refresh_fraction(.4,3.),1.)
        with self.assertRaises(ValueError):
            refresh_fraction(.1,-1.)

    def test_ratio_and_reference(self):
        c = GlobalF4Cache(10,2.,grid=(1,1,4),sigmas=torch.linspace(1,0,11))
        x = torch.tensor([[[1.],[1.],[1.],[5.]]])
        c.select(x)
        c.last.fill_(0)
        c.t = 1
        c.select(x)
        c.last.fill_(1)
        c.t = 2
        c.rate[:] = torch.tensor([1.,4.,2.,5.])
        y = x.clone()
        y[:,:2] += 1
        c.select(y)
        self.assertEqual(c.rows[-1]["global_f4"],.25)
        self.assertEqual(c.ids.tolist(),[1,3])
        torch.testing.assert_close(c.ref,torch.tensor([[[1.],[2.],[1.],[5.]]]))
        c.last[c.ids]=2
        c.t = 3
        c.select(y)
        self.assertAlmostEqual(c.rows[-1]["global_f4"],1/9)
        self.assertEqual(c.active,1)
        c.t = 4
        c.select(4*x)
        self.assertIsNone(c.ids)
        torch.testing.assert_close(c.ref,4*x)

    def test_branches(self):
        for warmup in (2,4):
            net = Tiny()
            net.norm_out = Norm()
            net.proj_out = Project()
            x = torch.linspace(-.1,.1,80).reshape(1,40,2)
            cache = GlobalF4Cache(10,3.,grid=(1,1,40),sigmas=torch.linspace(1,0,11),
                                  warmup=warmup,tail=2)
            with cache.install(net,lambda:branch):
                for t,level in enumerate([1,1,1.25,1.125,1.25,1.25,4,4,4,4]):
                    for branch in ("cond","uncond"):
                        y = net(x,torch.full_like(x,level),branch)
                        z = net.proj_out(net.norm_out(y,1.,2.))[0]
                        self.assertTrue(torch.isfinite(z).all())
            self.assertEqual([r["step"] for r in cache.rows if r["forced"]],
                             list(range(1,warmup+1))+[9,10])
            self.assertTrue(any(r["reason"]=="partial" for r in cache.rows))
            self.assertTrue(any(r["reason"]=="reuse" for r in cache.rows))
            self.assertIsNone(cache.max_age)

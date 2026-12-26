import unittest

import torch

from ratio_cache import RatioCache
from test_sparse import Tiny


class Tests(unittest.TestCase):
    def test_live(self):
        for mode in ("A", "B"):
            net = Tiny()
            cache = RatioCache(mode, torch.linspace(1, 0, 51), 50)
            with cache.install(net, lambda: branch):
                for t in range(50):
                    x = torch.linspace(0, 1, 24).reshape(1, 12, 2)*(1+t*.01)
                    for branch in ("cond", "uncond"):
                        self.assertTrue(torch.isfinite(net(x, branch=="uncond")).all())
            self.assertEqual([r["step"] for r in cache.rows if r["forced"]], [1,2,49,50])
            self.assertEqual(sum(r["active"] for r in cache.rows), int(cache.refreshes.sum()))

    def test_ranking_and_budget(self):
        x = torch.zeros(1, 6, 2)
        for mode in ("A","B"):
            c = RatioCache(mode, torch.linspace(1, 0, 51), 50)
            c.select(x)
            c.t = 12
            c.last[:] = torch.tensor([11, 11, 11, 11, 11, 0])
            c.rate[:] = torch.tensor([20., 0., 10., 9., 2., 0.])
            c.select(x)
            r = c.rows[-1]
            self.assertAlmostEqual(r["hist_fraction"], .5)
            self.assertAlmostEqual(r["mean_age"], 17/6, places=6)
            self.assertAlmostEqual(r["delta_sigma"], .02, places=6)
            self.assertEqual(c.ids.tolist(), [0,2,3])
            for bias, count in ((-1,0), (.17,2), (2,6)):
                c.weights = dict.fromkeys(c.weights, 0.)
                c.weights["intercept"] = bias
                c.select(x)
                self.assertEqual(c.active, count)
                self.assertEqual(c.ids is None, count==6)
                if count==2:
                    self.assertEqual(c.ids.tolist(), [0,2])

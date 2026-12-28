import csv
from pathlib import Path
import unittest

import torch

from time_cache import TimeCache


EXPECTED = [
        32760, 32760, 32760, 32760, 32760, 23727, 15057, 12666, 15380, 9377,
        10177, 9269, 9745, 9708, 9216, 9203, 9286, 9188, 9335, 9110,
        9738, 9131, 9630, 9711, 9771, 9535, 9775, 10335, 9491, 9659,
        10327, 9638, 9722, 9369, 9400, 9229, 9124, 9115, 9110, 9347,
        9569, 10697, 12405, 15233, 19830, 29305, 32760, 32760, 32760, 32760,
    ]

class TestTime(unittest.TestCase):
    def setUp(self):
        with Path(__file__).with_name("schedule.txt").open() as f:
            self.grid = [int(row["timestep"]) for row in csv.DictReader(f)]
        self.sigma = torch.tensor(self.grid)/1000

    def test_wrong_schedule(self):
        with self.assertRaises(ValueError):
            TimeCache(self.sigma, self.grid[::-1], "dynamic_sigma")

    def test_matched_schedule(self):
        for mode in ("historical_cfg", "dynamic_sigma"):
            with self.subTest(mode=mode):
                self.check_case(mode)

    def check_case(self, mode):
        cache = TimeCache(self.sigma, self.grid, mode)
        x = torch.zeros(1, 32760, 1)
        pos = torch.arange(32760)
        rate = torch.zeros(32760)
        prev = torch.zeros_like(rate)
        last = torch.zeros_like(pos)
        cache.model = type("Head", (), {"norm_out": staticmethod(lambda x: x)})
        cache.params = ()
        for t,count in enumerate(EXPECTED):
            cache.start(x, "cond", (), None)
            self.assertEqual(cache.active, count)
            active = torch.ones_like(pos, dtype=torch.bool)
            if count < len(pos):
                active.fill_(False)
                active[cache.ids] = True
                expected = rate*(self.sigma[last]-self.sigma[t])
                torch.testing.assert_close(cache.priorities[t], expected)
                self.assertGreaterEqual(expected[active].min(), expected[~active].max())
            now = 2 + 6 * ((pos * (t+1) + 17*t) % 137).float()
            for branch in ("cond", "uncond"):
                if branch == "uncond":
                    cache.start(x, branch, (), None)
                value = 2+(now-2)/6 if branch == "cond" else torch.full_like(now,2.)
                result = cache.merge(cache.take(value.view(1,-1,1)))
                cache.projected(lambda v:(v,), None, (result,))
            if t:
                change = (now-prev).abs()
                if mode == "dynamic_sigma":
                    change /= now
                rate[active] = change[active]/(self.sigma[last[active]]-self.sigma[t])
            prev[active] = now[active]
            last[active] = t
            torch.testing.assert_close(cache.rate, rate)
        self.assertEqual(cache.masks().sum(1).tolist(), EXPECTED)
        self.assertEqual(sum(EXPECTED), 753480)

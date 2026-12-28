import csv
from pathlib import Path
import unittest

import torch

from time_cache import TimeCache


EXPECTED = {
    "raw_e": [
        32760, 32760, 32760, 32760, 24610, 20901, 16719, 15199, 16904, 11715,
        12986, 11431, 8639, 12340, 9703, 9749, 11481, 9808, 9365, 10614,
        8649, 10104, 8810, 8688, 8604, 8965, 8598, 7953, 9043, 8765,
        7960, 8796, 8671, 9287, 9220, 9657, 10162, 10256, 10324, 11642,
        12105, 13561, 15011, 16820, 19169, 23183, 27993, 32760, 32760, 32760,
    ],
    "poly_e": [
        32760, 32760, 32760, 32760, 32760, 23727, 15057, 12666, 15380, 9377,
        10177, 9269, 9745, 9708, 9216, 9203, 9286, 9188, 9335, 9110,
        9738, 9131, 9630, 9711, 9771, 9535, 9775, 10335, 9491, 9659,
        10327, 9638, 9722, 9369, 9400, 9229, 9124, 9115, 9110, 9347,
        9569, 10697, 12405, 15233, 19830, 29305, 32760, 32760, 32760, 32760,
    ],
    "poly_e0": [
        32760, 32760, 32760, 32760, 20446, 20299, 17140, 14625, 17275, 10132,
        13189, 11009, 4991, 12329, 6327, 6013, 7826, 7186, 5360, 8177,
        3940, 8231, 4529, 6545, 5466, 6986, 6054, 5192, 8416, 7321,
        6893, 9197, 8266, 10534, 9873, 11813, 13100, 13591, 14755, 16782,
        17843, 19430, 21847, 23311, 25361, 27215, 29345, 32760, 32760, 32760,
    ],
}


EXPECTED["raw_e_sigma"] = EXPECTED["raw_e"]

class TestTime(unittest.TestCase):
    def setUp(self):
        with Path(__file__).with_name("schedule.txt").open() as f:
            self.grid = [int(row["timestep"]) for row in csv.DictReader(f)]
        self.sigma = torch.tensor(self.grid)/1000

    def test_wrong_schedule(self):
        with self.assertRaises(ValueError):
            TimeCache(self.sigma, self.grid[::-1])

    def test_replay(self):
        before = torch.random.get_rng_state()
        for mode, counts in EXPECTED.items():
            with self.subTest(mode=mode):
                self.check_case(mode, counts)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def check_case(self, mode, counts):
        cache = TimeCache(self.sigma, self.grid, mode)
        x = torch.empty(1, 32760, 1)
        pos = torch.arange(32760, dtype=torch.float32)
        values = [pos*0+2, 6*pos+8, 6*pos+2, 6*pos+14]
        scores = sum((b-a).abs()/b for a,b in zip(values,values[1:]))/3
        for t in range(50):
            cache.start(x, "uncond", (), None)
            self.assertEqual(cache.rows[-1]["forced"], int(t < 4 or t >= 48))
            if counts[t] == 32760:
                self.assertIsNone(cache.ids)
            else:
                self.assertEqual(cache.active, cache.ids.unique().numel())
                priority = scores
                if mode == "raw_e_sigma":
                    priority = scores * (cache.sigma[cache.last]-cache.sigma[t])
                self.assertGreaterEqual(priority[cache.ids].min(), priority.index_fill(0,cache.ids,-1).max())
            for branch in ("uncond","cond"):
                if branch == "cond": cache.start(x, branch, (), None)
                if t < 4:
                    u = torch.ones_like(pos)*2
                    value = u if branch=="uncond" else u+(values[t]-u)/6
                    result = value.reshape(1,-1,1)
                else:
                    result = None
                cache.projected(None, None, (result,))
            if t >= 3:
                torch.testing.assert_close(cache.rate,scores,atol=1e-6,rtol=1e-5)
        self.assertEqual(cache.masks().sum(axis=1).tolist(), counts)
        self.assertEqual(cache.signal, "fixed")
        self.assertEqual([row["active"] for row in cache.rows], counts)
        self.assertEqual(sum(row["active"] for row in cache.rows), 753480)
        self.assertIsNone(cache.max_age)

    def test_dynamic(self):
        for mode in ("dynamic_all", "dynamic_sigma"):
            with self.subTest(mode=mode):
                self.check_dynamic(mode)

    def check_dynamic(self, mode):
        cache = TimeCache(self.sigma, self.grid, mode)
        x = torch.empty(1, 32760, 1)
        pos = torch.arange(32760)
        prev = torch.zeros_like(pos, dtype=torch.float)
        rate = torch.zeros_like(prev)
        last = torch.zeros_like(pos)
        for t, count in enumerate(EXPECTED["raw_e"]):
            cache.start(x, "cond", (), None)
            self.assertEqual(cache.active, count)
            active = torch.ones_like(pos, dtype=torch.bool)
            if count < len(pos):
                active.fill_(False)
                active[cache.ids] = True
                expected = rate if mode == "dynamic_all" else rate*(self.sigma[last]-self.sigma[t])
                torch.testing.assert_close(cache.priorities[t], expected)
                self.assertGreaterEqual(expected[active].min(), expected[~active].max())
            now = 2 + 6 * ((pos * (t+1) + 17*t) % 137).float()
            cache.projected(None, None, ((2+(now-2)/6).view(1,-1,1),))
            self.assertEqual(cache.t, t)
            cache.start(x, "uncond", (), None)
            cache.projected(None, None, (torch.full_like(x, 2.),))
            update = active if mode == "dynamic_sigma" else torch.ones_like(active)
            if t:
                change = (now-prev).abs()/now
                if mode == "dynamic_all":
                    rate = change
                else:
                    rate[active] = change[active]/(self.sigma[last[active]]-self.sigma[t])
            prev[update] = now[update]
            last[active] = t
            torch.testing.assert_close(cache.previous.flatten(), prev)
            torch.testing.assert_close(cache.rate, rate)
        self.assertEqual(cache.masks().sum(1).tolist(), EXPECTED["raw_e"])
        self.assertEqual(cache.priority_maps().shape, (50,32760))

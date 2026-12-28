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
        for t in range(50):
            cache.select(x)
            self.assertEqual(cache.rows[-1]["forced"], int(t < 4 or t >= 48))
            if counts[t] == 32760:
                self.assertIsNone(cache.ids)
            else:
                self.assertEqual(cache.active, cache.ids.unique().numel())
                expected = torch.randperm(cache.n, generator=torch.Generator().manual_seed(123+t))
                self.assertTrue(torch.equal(cache.ids, expected[:counts[t]].sort().values))
            cache.commit()
        self.assertEqual(cache.masks().sum(axis=1).tolist(), counts)
        self.assertEqual(cache.signal, "fixed")
        self.assertEqual([row["active"] for row in cache.rows], counts)
        self.assertEqual(sum(row["active"] for row in cache.rows), 753480)
        self.assertIsNone(cache.max_age)

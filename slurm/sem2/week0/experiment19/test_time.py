import csv
from pathlib import Path
import unittest

import torch

from time_cache import TimeCache


EXPECTED = {
    "raw_e": [
        32760, 32760, 16675, 16947, 17768, 15090, 12071, 10974, 12204, 8458,
        9375, 8253, 6237, 8909, 7005, 7038, 8289, 7081, 6761, 7663,
        6245, 7295, 6360, 6273, 6212, 6473, 6208, 5742, 6529, 6328,
        5747, 6351, 6261, 6705, 6657, 6972, 7337, 7405, 7454, 8405,
        8739, 9790, 10837, 12144, 13839, 16737, 20210, 27292, 32760, 32760,
    ],
    "poly_e": [
        32760, 32760, 19964, 20617, 22614, 16284, 10334, 8693, 10556, 6436,
        6984, 6361, 6688, 6663, 6325, 6316, 6373, 6306, 6407, 6252,
        6683, 6267, 6609, 6665, 6706, 6544, 6709, 7093, 6514, 6629,
        7088, 6615, 6673, 6430, 6451, 6334, 6262, 6256, 6253, 6415,
        6567, 7341, 8514, 10454, 13610, 20112, 28615, 32760, 32760, 32760,
    ],
    "poly_e0": [
        32760, 32760, 7867, 10185, 15439, 15328, 12943, 11044, 13045, 7651,
        9959, 8313, 3769, 9310, 4778, 4540, 5910, 5427, 4047, 6175,
        2975, 6215, 3420, 4942, 4127, 5275, 4572, 3921, 6355, 5528,
        5205, 6944, 6242, 7954, 7455, 8920, 9892, 10263, 11142, 12672,
        13474, 14672, 16497, 17602, 19150, 20550, 22159, 25496, 32760, 32760,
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
        for mode, counts in EXPECTED.items():
            with self.subTest(mode=mode):
                self.check_case(mode, counts)

    def check_case(self, mode, counts):
        cache = TimeCache(self.sigma, self.grid, mode)
        x = torch.empty(1, 32760, 1)
        for t in range(50):
            cache.select(x)
            if counts[t] == 32760:
                self.assertIsNone(cache.ids)
            else:
                score = cache.rate * (self.sigma[cache.last] - self.sigma[t])
                self.assertEqual(cache.active, cache.ids.unique().numel())
                self.assertGreaterEqual(score[cache.ids].min(), score.index_fill(0, cache.ids, -1).max())
            if t:
                delta = torch.arange(1, cache.active+1).float().reshape(1, -1, 1)
                cache.pending.update(cond=delta, uncond=delta)
            cache.commit()
        self.assertEqual([row["active"] for row in cache.rows], counts)
        self.assertIsNone(cache.max_age)

import csv
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from time_cache import TimeCache
from test_sparse import Tiny

torch.set_num_threads(1)


class Tests(unittest.TestCase):
    def setUp(self):
        with Path(__file__).with_name("schedule.txt").open() as f:
            rows = list(csv.DictReader(f))
        self.grid = [int(r["timestep"]) for r in rows]
        self.s = torch.tensor(self.grid) / 1000

    def test_schedule(self):
        with self.assertRaises(ValueError):
            TimeCache(self.s, self.grid[::-1])
        state = TimeCache(self.s, self.grid)
        self.assertEqual(state.thresholds[:4], [None]*4)
        self.assertEqual(state.thresholds[-2:], [None]*2)
        self.assertAlmostEqual(state.thresholds[4], .023 / np.sqrt(.130400318))

        direct = TimeCache(self.s, self.grid, alpha=1)
        self.assertAlmostEqual(direct.thresholds[4], .0047958 / .130400318)
        self.assertEqual(direct.thresholds[-2:], [None]*2)
        with self.assertRaises(ValueError):
            TimeCache(self.s, self.grid, alpha=0.25)

    def test_sparse(self):
        state = TimeCache(self.s, self.grid)
        model = Tiny()
        x = torch.arange(12.).reshape(1, 6, 2) / 10
        with state.install(model, lambda: branch):
            for t in range(50):
                if t >= 4:
                    # Cover empty, singleton promotion, partial and complete steps.
                    state.rate.zero_()
                    state.rate[:[0, 1, 3, 6][t % 4]] = 1000.
                for branch in ("cond", "uncond"):
                    self.assertTrue(torch.isfinite(model(x, branch == "uncond")).all())
        counts = state.masks().sum(1).tolist()
        self.assertEqual(counts, [6]*4 + [0,2,3,6]*11 + [6,6])
        self.assertEqual(state.rows[5]["promoted"], 1)

    @unittest.skipUnless(os.getenv("NPZ_SUITE"), "Optional Experiment 12 replay")
    def test_replay(self):
        for case, expected in (("horse", (.482972, .486166)), ("harp", (.476491, .478752)),
                               ("street", (.584164, .578717))):
            with np.load(Path(os.environ["NPZ_SUITE"])/case/"42"/"measurements.npz") as z:
                e, s = z["cfg_mae"], z["sigmas"]
            for alpha, fraction in zip((0.5, 1.), expected):
                state = TimeCache(s, (s.astype(float)*1000).astype(int), alpha)
                x = torch.zeros(1, e.shape[1], 1)
                for t in range(50):
                    state.select(x)
                    if t:
                        idx = state.ids.numpy() if state.ids is not None else np.arange(e.shape[1])
                        error = e[t*(t-1)//2 + state.last.numpy()[idx], idx]
                        # Identical branch deltas give this measured guided error.
                        delta = torch.from_numpy(error).reshape(1, -1, 1)
                        state.pending = dict(cond=delta, uncond=delta)
                    state.commit()
                observed = state.masks().mean()
                print(case, alpha, observed)
                self.assertAlmostEqual(observed, fraction, places=5)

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
        self.assertAlmostEqual(state.thresholds[4], .02225 / np.sqrt(.130400318))

        direct = TimeCache(self.s, self.grid, alpha=1)
        self.assertAlmostEqual(direct.thresholds[4], .0046661 / .130400318)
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

    def test_relative_update(self):
        state = TimeCache(self.s, self.grid)
        x = torch.zeros(1, 4, 2)
        for t in range(5):
            if t == 4:
                state.rate[:] = torch.tensor([1000., 1., 1000., 2.])
            state.select(x)
            if t:
                # Guided difference [7, -5] has MAE 6. Guided fresh output
                # [8, -4] has magnitude 6 for even tokens and 12 for odd.
                u = torch.ones(1, state.active, 2)
                state.pending = dict(uncond=u, cond=u + torch.tensor([1., -1.]))
                scales = state.take(torch.tensor([1., 2., 1., 2.]).view(1,4,1))
                state.fresh = dict(uncond=2*u*scales, cond=torch.tensor([3., 1.])*scales)
            state.commit()
            if t:
                expected = torch.tensor([1., .5, 1., .5]) / (self.s[t-1]-self.s[t])
                if t == 4:
                    expected[1::2] = torch.tensor([1., 2.])
                torch.testing.assert_close(state.rate, expected)

    @unittest.skipUnless(os.getenv("NPZ_27"), "Optional Experiment 27 replay")
    def test_replay(self):
        for case, expected in (("harp", (.447349, .452959)), ("street", (.606368, .595356))):
            with np.load(Path(os.environ["NPZ_27"])/case/"measurements.npz") as z:
                e, s, mag = z["cfg_mae"], z["sigmas"], z["velocity_l1"]
            for alpha, fraction in zip((0.5, 1.), expected):
                state = TimeCache(s, (s.astype(float)*1000).astype(int), alpha)
                x = torch.zeros(1, e.shape[1], 1)
                for t in range(50):
                    state.select(x)
                    if t and state.active:
                        idx = state.ids.numpy() if state.ids is not None else np.arange(e.shape[1])
                        error = e[t*(t-1)//2 + state.last.numpy()[idx], idx]
                        delta = torch.from_numpy(error).reshape(1, -1, 1)
                        velocity = torch.from_numpy(mag[t, idx]).reshape(1, -1, 1)
                        state.pending = dict(cond=delta, uncond=delta)
                        state.fresh = dict(cond=velocity, uncond=velocity)
                    state.commit()
                self.assertAlmostEqual(state.masks().mean(), fraction, delta=.00001)

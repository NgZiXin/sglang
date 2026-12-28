import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from probe import KVProbe, TimeCache
from test_sparse import Tiny


class TestProbe(unittest.TestCase):
    def test_paired_attention(self):
        with (Path(__file__).resolve().parents[1]/"experiment26/schedule.txt").open() as f:
            grid = [int(r["timestep"]) for r in csv.DictReader(f)]
        sigma = torch.tensor(grid) / 1000
        baseline, probe = TimeCache(sigma, grid), KVProbe(sigma, grid)
        model = Tiny()
        results = []
        for state in (baseline, probe):
            outputs = []
            with state.install(model, lambda: branch):
                for t in range(50):
                    x = torch.arange(12.).reshape(1,6,2)/10 + .05*t
                    if 4 <= t < 48:
                        state.rate.zero_()
                        state.rate[:[3,0,1,6][t%4]] = 1000
                    for branch in ("cond", "uncond"):
                        outputs.append(model(x, branch=="uncond"))
            results.append(torch.stack(outputs))
        torch.testing.assert_close(*results, atol=0, rtol=0)
        np.testing.assert_array_equal(baseline.masks(), probe.masks())
        torch.testing.assert_close(baseline.rate, probe.rate)
        with tempfile.TemporaryDirectory() as folder:
            probe.save(Path(folder), probe.masks(), probe.priority_maps().numpy())
            with np.load(Path(folder)/"paired.npz") as z:
                active = probe.masks()
                self.assertTrue(np.all(z["dense_gap"][:4] == 0))
                self.assertGreater(z["dense_gap"][4,active[4]].mean(), 1e-5)
                self.assertLess(z["fresh_dense_gap"][active].max(), 1e-4)
                self.assertGreater(abs(z["fresh_change"]-z["live_change"]).max(), 1e-5)
                self.assertTrue(np.all(z["live_change"][~active] == 0))

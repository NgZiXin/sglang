import csv
import os
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from intervals import compare, first_crossing


class TestIntervals(unittest.TestCase):
    def test_first_strict_crossing(self):
        e = np.array([[.2, .1, .05], [0., .12, .1], [.3, .13, .02]])
        np.testing.assert_array_equal(first_crossing(e, .1), [0, 1, 3])

    def test_pair_counts(self):
        rng = np.random.default_rng(4)
        x, y = rng.integers(0, 11, (2, 55))
        pairs = [(x[i]-x[j])*(y[i]-y[j]) for i, j in combinations(range(55), 2)]
        m = compare(x, y, 10)
        self.assertEqual(m["strict_pairs"], np.count_nonzero(pairs))
        self.assertEqual(m["reversals"], sum(p < 0 for p in pairs))
        ranks = [np.array([(v < z).sum() + .5*(v == z).sum() for z in v]) for v in (x, y)]
        self.assertAlmostEqual(m["spearman"], np.corrcoef(*ranks)[0, 1])

    def test_global_change(self):
        x = np.array([0, 0, 1, 2, 4])
        self.assertEqual(compare(x, x*2, 10)["reversal_rate"], 0)
        self.assertEqual(compare(x, 10-x, 10)["reversal_rate"], 1)
        self.assertTrue(np.isnan(compare(x, x*0, 10)["reversal_rate"]))

    def test_dense(self):
        import torch
        from capture import Recorder

        class Block(torch.nn.Module):
            def forward(self, x, delta):
                return x + delta

        class Head(torch.nn.Module):
            def forward(self, x):
                return x, None

        model = SimpleNamespace(blocks=[Block()], norm_out=torch.nn.Identity(), proj_out=Head())
        batch = SimpleNamespace(is_warmup=False, enable_teacache=False, enable_spectrum=False)
        x = torch.arange(1., 5.).reshape(1, 4, 1)
        with tempfile.TemporaryDirectory() as d, patch.dict(
            os.environ, INTERVAL_DIR=d, INTERVAL_CFG="6", INTERVAL_STEPS="6",
            HORIZON="3", TOLERANCES="7 14"
        ):
            recorder = Recorder()
            for t in range(1, 7):
                for negative in (True, False):
                    batch.is_cfg_negative = negative
                    ctx = SimpleNamespace(forward_batch=batch, current_timestep=t-1)

                    def run():
                        z = model.blocks[0](t*x, t*x*(1 if negative else 2))
                        return model.proj_out(model.norm_out(z))[0]

                    out = recorder.record(model, ctx, run)
                    torch.testing.assert_close(out, t*x*(2 if negative else 3))
            for a in range(3):
                np.testing.assert_array_equal(recorder.study.maps[14][a], [2,1,0,0])
            with open(Path(d)/"analysis"/"summary.csv") as f:
                rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 2)
                self.assertEqual({r["mode"] for r in rows}, {"residual"})
            self.assertFalse(list(Path(d).rglob("*.npz")))


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import numpy as np

from history import experiment, score


class TestHistory(unittest.TestCase):
    def test_causal_gap_and_lag(self):
        # Past (1, 5), future (5, 7). No intermediate measurements exist.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            x = np.arange(10.)
            for step, lag, y in [(5, 4, x), (7, 2, x[::-1])]:
                np.savez(p / f"step_{step:03}_lag_{lag}.npz", cfg_mae=y,
                         cond_raw=x[::-1], cond_residual_abs=x,
                         cond_residual_rel=x[::-1])
            rows = list(experiment(p, 7, [2], [4], .1, True, False))
            self.assertEqual(len(rows), 7)
            r = {item["signal"]: item for item in rows}
            self.assertEqual(r["cfg_mae"]["anchor"], 5)
            self.assertAlmostEqual(r["cfg_mae"]["spearman"], -1)
            self.assertEqual(r["cond_residual_rel"]["recall"], 1)
            self.assertEqual(r["cond_residual_abs"]["recall"], 0)
            self.assertAlmostEqual(r["cfg_mae+input"]["recall"], .1)

    def test_matched(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            x = np.arange(10.)
            for step, lag in [(5, 1), (5, 4), (6, 1)]:
                np.savez(p / f"step_{step:03}_lag_{lag}.npz", cfg_mae=x,
                         cond_raw=x, cond_residual_rel=x)
            rows = list(experiment(p, 6, [1], [1, 4], .1, False, True))
            self.assertEqual(len(rows), 10)
            self.assertEqual({r["anchor"] for r in rows}, {5})

    def test_constant(self):
        x = np.ones(10)
        row = next(score({"cfg_mae": x}, {"cfg_mae": x, "cond_raw": x}, .1))
        self.assertTrue(np.isnan(row["spearman"]))
        self.assertAlmostEqual(row["error_removed"], .1)


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyze import analyze, evaluate


class TestToken(unittest.TestCase):
    def test_selection(self):
        y = np.arange(8.)
        for x, rho, recall in [(y, 1, 1), (-y, -1, 0)]:
            m, mask = evaluate(x, y, .25, (2, 2, 2))
            self.assertAlmostEqual(m["spearman"], rho)
            self.assertEqual(m["recall"], recall)
            self.assertAlmostEqual(m["oracle_removed"], 13 / 28)
            self.assertAlmostEqual(m["error_removed"], (13 if rho == 1 else 1) / 28)
            self.assertEqual(evaluate(x, y, .25, (2, 2, 2), mask)[0]["mask_overlap"], 1)

    def test_constant(self):
        m, _ = evaluate(np.ones(8), np.arange(8.), .25, (2, 2, 2))
        self.assertTrue(np.isnan(m["spearman"]))
        self.assertEqual(m["recall"], .25)
        self.assertEqual(m["error_removed"], .25)

    def test_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for lag in (1, 4):
                for step in range(lag + 1, 7):
                    keys = [b + "_" + k for b in ("cond", "uncond")
                            for k in ("raw", "mod", "residual_rel", "mae")]
                    np.savez(p / f"step_{step:03}_lag_{lag}.npz",
                             **{k: np.arange(8.) for k in keys + ["cfg_mae"]})
            analyze(p, 6, (2, 2, 2))
            self.assertEqual(len((p / "summary.csv").read_text().splitlines()), 61)
            self.assertEqual(len((p / "steps.csv").read_text().splitlines()), 211)


if __name__ == "__main__":
    unittest.main()

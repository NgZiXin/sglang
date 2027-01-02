"""CPU checks for the run matrix, timing and paired video metrics."""
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import benchmark as bench
import compare


class TestComparison(unittest.TestCase):
    def test_matrix(self):
        cases = list(bench.cases())
        self.assertEqual(len(cases), 42)
        self.assertEqual(len(set(cases)), 42)
        for key, method, tau in cases:
            args, env = bench.command(Path("out"), key, method, tau)
            self.assertEqual(args[args.index("--seed")+1], "42")
            self.assertEqual(args[args.index("--prompt")+1], bench.PROMPTS[key])
            self.assertEqual("--enable-teacache" in args, method == "vanilla")
            if method == "tokenwise":
                self.assertIn("experiment15", args[1])
                self.assertEqual(env["TOKEN_TEA_THRESH"], tau)
            elif method == "vanilla":
                self.assertEqual(env["TEACACHE_THRESH"], tau)
            else:
                self.assertFalse(tau)

    def test_reports(self):
        def synthetic(path):
            offset = 0 if path.parent.name == "full" else 1 if "vanilla" in str(path.parent.name) else 2
            return [np.full((10, 10, 3), v, np.uint8) for v in (0, offset)]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for case in bench.cases():
                folder = bench.directory(root, *case)
                folder.mkdir(parents=True)
                (folder / "complete.json").write_text("{}")
                ms = {"full": 1000, "vanilla": 500, "tokenwise": 250}[case[1]]
                steps = [dict(step=i, duration_ms=ms if i else 99999) for i in range(50)]
                (folder / "perf.json").write_text(json.dumps(dict(denoise_steps_ms=steps)))
            with patch.object(compare, "frames", synthetic):
                compare.compare(root)
            for name, count in (("runs", 42), ("summary", 7), ("paired", 18), ("paired_summary", 3)):
                with (root / (name + ".csv")).open() as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), count)
                if name == "runs":
                    self.assertEqual(float(rows[0]["denoise_s"]), 49)
                    self.assertEqual(float(rows[0]["steps_11_50_s"]), 40)
                    self.assertAlmostEqual(float(rows[1]["ssim"]), (1+6.5025/7.5025)/2)
                    self.assertAlmostEqual(float(rows[1]["temporal_mae"]), 1/255)
                if name.startswith("paired"):
                    self.assertEqual(float(rows[0]["token_speedup_vs_vanilla"]), 2)
                    self.assertAlmostEqual(float(rows[0]["delta_psnr_db"]), -10*math.log10(4))
            (folder / "perf.json").write_text(json.dumps(dict(denoise_steps_ms=steps[:-1])))
            with self.assertRaises(ValueError):
                bench.timing(folder)


if __name__ == "__main__":
    unittest.main()

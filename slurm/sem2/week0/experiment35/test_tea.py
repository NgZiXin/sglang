import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

from generate import summarize_calls, write_csv
from summarize import summarize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"experiment26"))
from report import report


class TestSweep(unittest.TestCase):
    def test_bad_pairs(self):
        calls = [(False, False), (True, False)] * 50
        for index in (0, 11):
            bad = calls.copy()
            bad[index] = (bool(index % 2), True)
            with self.assertRaises(RuntimeError):
                summarize_calls(bad, 0.04)
        with self.assertRaises(RuntimeError):
            summarize_calls(calls[:-2], 0.04)
        with self.assertRaises(RuntimeError):
            summarize_calls([(False, True), (True, True)] * 50, 0.04)

    def test_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for policy in ("dense", "0.04"):
                folder = root/policy
                folder.mkdir()
                calls = [(neg, policy != "dense" and i >= 34)
                         for i in range(50) for neg in (False, True)]
                rows, stats = summarize_calls(calls, None if policy == "dense" else 0.04)
                write_csv(folder/"activity.csv", rows)
                (folder/"metrics.json").write_text(json.dumps(dict(stats, policy=policy)))
                (folder/"seed.txt").write_text("42")
                timings = [dict(step=i, duration_ms=20 if policy=="dense" else 10)
                           for i in range(50)]
                (folder/"perf.json").write_text(json.dumps(dict(denoise_steps_ms=timings)))
                report(folder)
                self.assertTrue((folder/"refresh.svg").exists())
            summarize(root)
            with (root/"summary.csv").open() as fp:
                dense, cached = csv.DictReader(fp)
            self.assertEqual(float(dense["active_fraction"]), 1)
            self.assertEqual(float(cached["active_fraction"]), 0.68)
            self.assertEqual(float(cached["speedup"]), 2)


if __name__ == "__main__":
    unittest.main()

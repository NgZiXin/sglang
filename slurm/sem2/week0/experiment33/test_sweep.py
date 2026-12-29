import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sweep
from run_cache import configure, SCALES, SIGNAL, ORIGINAL
from time_cache import TimeCache


class Tests(unittest.TestCase):
    def test_threshold(self):
        with (sweep.HERE.parent/"experiment26/schedule.txt").open() as f:
            grid = [int(r["timestep"]) for r in csv.DictReader(f)]
        with patch.dict(SCALES), patch.dict(os.environ):
            for alpha, starts in sweep.START.items():
                self.assertEqual(ORIGINAL[alpha], sweep.BASELINES[SIGNAL][alpha][0])
                for lam in starts:
                    configure(lam, alpha)
                    state = TimeCache([v/1000 for v in grid], grid, alpha)
                    self.assertEqual(hasattr(state,"fresh"), SIGNAL == "relative")
                    self.assertAlmostEqual(state.thresholds[4], lam/.130400318**alpha)
                    self.assertEqual([i+1 for i,t in enumerate(state.thresholds) if t is None],
                                     [1,2,3,4,49,50])
                with self.assertRaises(ValueError):
                    configure(ORIGINAL[alpha], alpha)

    def test_bounds(self):
        self.assertIsNone(sweep.next_lambda([(.020,.639),(.016,.70)], SIGNAL, .5))
        self.assertLess(sweep.next_lambda([(.020,.59),(.016,.61)], SIGNAL, .5),.016)
        self.assertTrue(.020 < sweep.next_lambda([(.020,.66),(.016,.73)], SIGNAL, .5) < .023)
        self.assertIsNone(sweep.next_lambda([(.02,.5)]*4, SIGNAL, .5))

    def test_sweep(self):
        def generate(args, check):
            folder, lam, alpha = Path(args[-4]), float(args[-3]), float(args[-2])
            self.assertEqual(args[-1], SIGNAL)
            mode = "historical_cfg_sqrt_poly" if alpha == .5 else "historical_cfg_poly"
            if SIGNAL == "relative":
                mode = "relative_" + mode
            folder.mkdir()
            count = round(32760*(1.04-22*lam*(5 if alpha==1 else 1)))
            (folder/"seed.txt").write_text("42")
            (folder/"metrics.json").write_text(json.dumps(dict(
                lambda_value=lam, alpha=alpha, max_age=None, mode=mode,
                active_fraction=count/32760)))
            with (folder/"steps.csv").open("w", newline="") as stream:
                w = csv.writer(stream)
                w.writerow(["step","active","fraction","duration_ms"])
                for i in range(1,51):
                    w.writerow([i,count,count/32760,1000])
        with tempfile.TemporaryDirectory() as tmp, patch("sweep.subprocess.run",generate):
            sweep.main(Path(tmp), SIGNAL)
            with (Path(tmp)/"summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["closest"] for r in rows],["0","0","1"]*2)
            self.assertEqual(len({r["video"] for r in rows}), 6)
            self.assertLess(abs(float(rows[-1]["gap_pp"])),.5)

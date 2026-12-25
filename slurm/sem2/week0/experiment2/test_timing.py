import csv
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from capture import Recorder
from error_study import GAPS, HORIZON, corr, crossing, ranks, signals, timing, triggers


class Tests(unittest.TestCase):
    def test_censoring(self):
        y = torch.tensor([[1., 2., 0., 0., 2.], [2., 0., 0., 0., 0.]])
        truth = crossing(y, 1.)
        self.assertEqual(truth.tolist(), [2, 1, 3, 3, 1])
        pred = torch.tensor([[1, 3, 3, 2, 1]])
        self.assertEqual(timing(pred, truth, 2).tolist(), [[3, 3, 2, 1, 1, 2, 1, 2, 1, 4]])

    def test_stats(self):
        x = torch.tensor([[2., 1., 2., 4.], [1., 1., 1., 1.]])
        self.assertEqual(ranks(x)[0].tolist(), [1.5, 0., 1.5, 3.])
        r = corr(x, -x)
        self.assertAlmostEqual(r[0].item(), -1., places=5)
        self.assertTrue(torch.isnan(r[1]))

    def test_only_past_and_front(self):
        sigma = torch.arange(20.).square()
        a = 9
        past = torch.full((9, 2), 8.)
        maps = {(a, g): dict(middle=past, cfg=past) for g in GAPS}
        for j in range(1, HORIZON+1):
            maps[a+j, j] = dict(cfg=past+100, front_abs=past+1, front_rel=past+2)
        y, keys, x = signals(3, maps, sigma, a)
        self.assertEqual(y[0, 0], 108.)
        self.assertEqual(x[keys.index((3, "cfg_step", 4)), 1, 0], 4.)
        self.assertAlmostEqual(x[keys.index((3, "middle_sigma", 4)), 1, 0].item(),
                               8*(121-81)/(81-25), places=5)
        self.assertEqual(x[keys.index((3, "front_abs", 0)), 1, 0], 9.)
        self.assertEqual(len(signals(0, maps, sigma, a)[1]), 22)

    def test_raw_sweep(self):
        torch.set_num_threads(1)

        class Block(torch.nn.Module):
            def forward(self, x, delta):
                return x+delta

        class Head(torch.nn.Module):
            def forward(self, x):
                return x, None

        model = SimpleNamespace(blocks=[Block() for _ in range(9)],
                                norm_out=torch.nn.Identity(), proj_out=Head())
        batch = SimpleNamespace(is_warmup=False, enable_teacache=False, enable_spectrum=False,
                                scheduler=SimpleNamespace(sigmas=torch.linspace(1, 0, 51)))
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, TIMING_DIR=d,
                                                            TIMING_STEPS="50", TIMING_CFG="6"):
            path = Path(d)
            rec = Recorder()
            x = torch.arange(1., 9.).reshape(1, 8, 1) / 5000
            for t in range(1, 51):
                for neg in (True, False):
                    batch.is_cfg_negative = neg
                    ctx = SimpleNamespace(forward_batch=batch, current_timestep=t-1)

                    def run():
                        h = x
                        for block in model.blocks:
                            h = block(h, t*(1 if neg else 2)*x)
                        return model.proj_out(model.norm_out(h))[0]

                    out = rec.record(model, ctx, run)
                    torch.testing.assert_close(out, (1+9*t*(1 if neg else 2))*x)
                if t == 10:
                    maps = rec.study.maps[10, 4]
                    torch.testing.assert_close(maps["cfg"][3], 7*6*4*x.flatten())
                    torch.testing.assert_close(maps["front_abs"][3], 2*3*4*x.flatten())
            self.assertFalse((path/"calibration.csv").exists())
            self.assertFalse(list(path.glob("*.npz")))
            count_rows = 8*(9*(11+32) + (214-18)*34)
            for name, count in (("estimates", 214), ("timing", count_rows), ("sweep", count_rows)):
                with (path/(name+".csv")).open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), count)
                if name == "timing":
                    for row in rows:
                        self.assertAlmostEqual(sum(float(row[k]) for k in
                            ("exact", "early", "late", "both_censored")), 1)
                    first = rows[0]
                    # Age > 3 refreshes on step 4. F0 actual errors are 0.0126*i*age.
                    age3 = rows[3*8]
                    self.assertEqual(float(age3["trigger"]), 3.)
                    self.assertAlmostEqual(float(age3["early"]), 1/8)
                    self.assertAlmostEqual(float(age3["exact"]), 0.)
                    self.assertAlmostEqual(float(age3["late"]), 7/8)
                    self.assertEqual(int(first["windows"]), 256)
                    self.assertEqual(int(first["anchors"]), 32)
                    # F0 error increases by 7*9*2/10000 per age on token one.
                    # At tolerance .06 even that token crosses by age 5.
                    self.assertEqual(float(first["actual_cross"]), 1.0)
                    self.assertEqual(float(rows[7]["actual_cross"]), 7/8)
                if name == "sweep":
                    self.assertAlmostEqual(float(rows[3*8]["recompute"]), .7)
                    err = .0126*np.outer(np.arange(1, 11), np.arange(1, 9))
                    self.assertAlmostEqual(float(rows[3*8]["unsafe_reuse"]), (err[:3] > .06).mean())
                    self.assertAlmostEqual(float(rows[3*8]["remaining_mae"]), err[:3].sum()/80)
                    for row in rows:
                        self.assertTrue(0 <= float(row["recompute"]) <= 1)


if __name__ == "__main__":
    unittest.main()

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import sweep as s
from f4_cache import F4Cache


class TestSweep(unittest.TestCase):
    def test_forced_steps_and_floor(self):
        for w in (2, 5, 8, 10):
            state = F4Cache("f4_relative", 50, s.CONTROL, warmup=w)
            for t in range(50):
                state.t = t
                state.select(torch.ones(1, 6, 2))
                expected = t < w or t >= 48 or (t-w+1) % 10 == 0
                self.assertEqual(state.active, 6 if expected else 0)
                if state.active:
                    state.last.fill_(t)
            if w == 10:
                self.assertEqual(sum(r["fraction"] for r in state.rows), 15)

    def test_missed_target(self):
        results = iter([.6, .38, .44, .47])
        best = s.search(lambda t: dict(block_fraction=next(results)), 4)
        self.assertEqual(best["block_fraction"], .44)

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as d, patch("sweep.subprocess.run") as run:
            for mode, w in s.CASES:
                s.launch(Path(d), mode, w, .2, Path(d)/"ref.npy")
                args = run.call_args.args[0]
                env = run.call_args.kwargs["env"]
                self.assertTrue(Path(args[1]).exists())
                self.assertEqual(Path(args[1]).parent.name,
                                 "experiment4" if mode == "cfg_sigma" else "experiment5")
                self.assertEqual((env["WARMUP"], env["TOKEN_MODE"]), (str(w), mode))

    def test_sweep(self):
        def fake(folder, mode, w, threshold, ref):
            dense = mode == "dense"
            first = threshold == s.CONTROL
            n = 32760
            if dense:
                count = 50*n
            elif mode == "cfg_sigma":
                count = (18 if first else 21)*n
            else:
                count = (18 if first and w == 10 else 14 if first else 16)*n
            forced = w+2
            rows = []
            for i in range(1, 51):
                if i <= w or i > 48 or dense:
                    active = n
                elif mode == "global_relative":
                    active = n if i <= count//n-2 else 0
                else:
                    active = round((count-forced*n)/(50-forced))
                rows.append(dict(step=i, active=active, padding=0))
            s.write(folder/"activity.csv", rows)
            active = sum(r["active"] for r in rows)/(n*50)
            work = active if mode == "cfg_sigma" else (4+26*active)/30
            m = dict(mode=mode, steps=50, tokens=n, warmup=w, tail=2, max_age=10,
                     threshold=threshold, active_fraction=active, block_fraction=work,
                     latent_rel_l1=0 if first else .5, peak_allocated_gib=10)
            (folder/"metrics.json").write_text(json.dumps(m))
            perf = [dict(step=i, duration_ms=10) for i in range(50)]
            (folder/"perf.json").write_text(json.dumps(dict(denoise_steps_ms=perf)))

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            s.sweep(root, root/"dense.npy", fake,
                    lambda folder: dict(frames=81, rgb_mae=.1, psnr_db=20))
            with (root/"summary.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 7)
            for row in rows[1:]:
                self.assertEqual(row["matched"], "True")
                self.assertEqual(float(row["latent_rel_l1"]), .5)
                self.assertEqual(float(row["threshold"]) > s.CONTROL, row["warmup"] == "10")
            with (root/"fixed_threshold.csv").open() as f:
                controls = list(csv.DictReader(f))
            self.assertEqual([float(r["threshold"]) for r in controls[1:]], [s.CONTROL]*6)


if __name__ == "__main__":
    unittest.main()

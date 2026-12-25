"""Run with python -B test_db.py. Torch tests use CPU only."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from analyze import experiment, scores, summarize
from settings import FRONTS

try:
    import torch
except ImportError:
    torch = None


class Ranking(unittest.TestCase):
    def test_separate_predictors_and_targets(self):
        x = np.arange(10.)
        old = dict(cfg_mae=x[::-1], middle_abs=x, middle_rel=x)
        now = dict(front_abs=x, front_rel=x[::-1], cfg_mae=x, middle_abs=x[::-1])
        rows = {(r["target"], r["signal"]): r for r in scores(now, old, .1)}
        front = rows["cfg_mae", "front_abs"]
        self.assertEqual(front["recall"], 1)
        self.assertEqual(front["delta_recall"], 1)
        self.assertAlmostEqual(front["error_share"], 9/45)
        self.assertAlmostEqual(rows["middle_abs", "front_abs"]["spearman"], -1)
        tied = rows["cfg_mae", "front_abs+past_cfg_mae"]
        self.assertTrue(np.isnan(tied["spearman"]))
        self.assertAlmostEqual(tied["recall"], .1)

    def test_online(self):
        from analyze import OnlineAnalysis, report
        from contextlib import redirect_stdout
        import io
        rng = np.random.default_rng(12)
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            path = Path(d)
            (path / "back.txt").write_text("0")
            online = OnlineAnalysis(path, 0, 18)
            for step in range(1, 19):
                maps = {}
                for gap in (1, 2, 4, 6, 8):
                    if gap >= step:
                        continue
                    maps[gap] = {key: rng.random((8, 10)) for key in (
                        "front_abs", "front_rel", "middle_abs", "middle_rel", "cfg_mae")}
                    np.savez(path / f"step_{step:03}_lag_{gap}.npz", fronts=FRONTS,
                             back=0, **maps[gap])
                online.add(step, maps)
            report(list(experiment(path, 18, .1, True)), path / "offline")
            for name in ("summary.csv", "steps.csv", "overall.csv"):
                self.assertEqual((path / "offline" / name).read_bytes(),
                                 (path / "analysis" / name).read_bytes())

    def test_timing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "back.txt").write_text("0")
            x = np.tile(np.arange(10.), (len(FRONTS), 1))
            for gap in (1, 2, 4, 6, 8):
                for step in (9, 9 + gap):
                    y = x[:, ::-1] if step == 9 and gap == 4 else x
                    np.savez(path / f"step_{step:03}_lag_{gap}.npz", back=0,
                             fronts=FRONTS, front_abs=x, front_rel=x, middle_abs=x,
                             middle_rel=x, cfg_mae=y)
            result = list(experiment(path, 17, .1, True))
            self.assertEqual(len(result), 8*5*3*11*2)
            self.assertEqual({r["gap"] for r in result}, {1, 2, 4, 6, 8})
            self.assertEqual({r["lag"] for r in result}, {1, 4, 8})
            self.assertEqual({r["front"] for r in result}, set(range(1, 9)))
            for row in result:
                if row["signal"] == "past_cfg_mae" and row["target"] == "cfg_mae":
                    self.assertEqual(row["recall"], float(row["gap"] != 4))
            self.assertEqual(len(list(summarize(result, ["front", "signal"]))), 88)


@unittest.skipUnless(torch is not None, "Requires PyTorch")
class Capture(unittest.TestCase):
    def test_dense_replay(self):
        from capture import Recorder

        class Block(torch.nn.Module):
            def __init__(self, scale):
                super().__init__()
                self.scale = scale

            def forward(self, x, increment, *, gain):
                return x * self.scale + increment * gain

        class Projection(torch.nn.Module):
            def forward(self, x):
                return x * 3, None

        model = SimpleNamespace(
            blocks=[Block(1) for _ in range(10)] + [Block(2), Block(2)],
            norm_out=torch.nn.Identity(), proj_out=Projection())
        x = torch.arange(1., 11.).reshape(1, 10, 1)
        batch = SimpleNamespace(is_warmup=False, enable_teacache=False, enable_spectrum=False)
        for back in (0, 2):
            with tempfile.TemporaryDirectory() as d, patch.dict(
                os.environ, DB_DIR=d, DB_BACK=str(back), DB_CFG="6", DB_SAVE_NPZ="1"
            ):
                with patch.dict(os.environ, DB_SAVE_NPZ="0"):
                    rec = Recorder()
                for t in range(1, 11):
                    if t == 10:
                        self.assertFalse(list(Path(d).glob("*.npz")))
                        rec.save_npz = True
                    for neg in (False, True):
                        batch.is_cfg_negative = neg
                        ctx = SimpleNamespace(forward_batch=batch, current_timestep=t-1)
                        delta = t * (1 if neg else 2) * x

                        def run():
                            h = x
                            for layer in model.blocks:
                                h = layer(h, delta, gain=1)
                            return model.proj_out(model.norm_out(h))[0]

                        observed = rec.record(model, ctx, run)
                        torch.testing.assert_close(observed, 3 * (4*x + 43*delta))
                for gap in (2, 6):
                    with np.load(Path(d) / f"step_010_lag_{gap}.npz") as data:
                        np.testing.assert_array_equal(data["fronts"], range(1, 9))
                        np.testing.assert_allclose(data["front_abs"][:, 0],
                                                   2 * gap * np.arange(1, 9))
                with np.load(Path(d) / "step_010_lag_8.npz") as f:
                    for i, n in enumerate(FRONTS):
                        factor = 43-n if back == 0 else 4*(10-n)
                        np.testing.assert_allclose(f["cfg_mae"][i], 3*7*8*factor*x.numpy().ravel())
                        np.testing.assert_allclose(f["front_rel"][i], 4)
                        np.testing.assert_allclose(f["front_abs"][i], 16*n*x.numpy().ravel())
                        np.testing.assert_allclose(f["middle_abs"][i],
                                                   16*(43-n if not back else 10-n)*x.numpy().ravel())


if __name__ == "__main__":
    unittest.main()

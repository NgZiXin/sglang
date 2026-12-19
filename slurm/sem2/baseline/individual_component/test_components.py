"""CPU smoke test with two independent CFG histories and cancelling updates."""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from capture_components import Recorder, measure
from plot_components import plot


class Norm(torch.nn.Module):
    def forward(self, x, update):
        return x, x.float() + update


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn_residual_norm = Norm()
        self.cross_attn_residual_norm = Norm()

    def forward(self, x, scale):
        _, y = self.self_attn_residual_norm(x, 10 * scale)
        _, z = self.cross_attn_residual_norm(y.to(x.dtype), -8 * scale)
        return z.to(x.dtype) + 3 * scale


class TestComponents(unittest.TestCase):
    def test_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "num_steps.txt").write_text("3")
            recorder = Recorder(folder, 3)
            batch = SimpleNamespace(is_warmup=False, enable_teacache=False,
                                    enable_spectrum=False)
            model = SimpleNamespace(blocks=[Block(), Block()])
            for i in range(3):
                ctx = SimpleNamespace(current_timestep=i, forward_batch=batch)
                for negative in (False, True):
                    batch.is_cfg_negative = negative
                    scale = (i + 1) * (2 if negative else 1)

                    def run():
                        x = torch.tensor([[[i]]], dtype=torch.bfloat16)
                        for block in model.blocks:
                            x = block(x, scale)
                        return x

                    self.assertEqual(recorder.record(model, ctx, run).item(), i + 10 * scale)
            with (folder / "steps.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 12)
            for j, row in enumerate(rows):
                self.assertEqual(float(row["contribution_pct"]), [200, -160, 60][j % 3])
                self.assertAlmostEqual(float(row["residual_cosine_similarity"]), 1)
                self.assertAlmostEqual(float(row["mean_cosine_similarity"]), 1)
                self.assertEqual(float(row["mean_relative_l1"]), 1 if j < 6 else 0.5)
                self.assertEqual(float(row["residual_diff_l1"]), 10 if j % 6 < 3 else 20)
            with (folder / "blocks.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 24)
            plot(folder)
            for branch in ("conditional", "unconditional"):
                self.assertTrue((folder / f"{branch}.png").is_file())

    def test_cosine(self):
        x = torch.tensor([[[1., 0.]]])
        y = torch.tensor([[[0., 1.]]])
        z = torch.zeros_like(x)
        rows, summary = measure([z, x, x+y, 2*x+y], [z, -x, z, y])
        self.assertEqual([r["cosine_similarity"] for r in rows], [-1, 0, 0])
        self.assertAlmostEqual(summary[0]["residual_cosine_similarity"], 1 / 5**0.5)

    def test_zero(self):
        states = [torch.zeros(1)] * 4
        _, summary = measure(states, states)
        self.assertEqual(summary[0]["valid_blocks"], 0)
        self.assertEqual(summary[0]["valid_cosine_blocks"], 0)
        self.assertTrue(torch.isnan(torch.tensor(summary[0]["residual_cosine_similarity"])))
        self.assertTrue(torch.isnan(torch.tensor(summary[0]["contribution_pct"])))


if __name__ == "__main__":
    unittest.main()

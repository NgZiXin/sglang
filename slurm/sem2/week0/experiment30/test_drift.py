import csv
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch

from drift import DriftCache, distance, first_kv
from types import SimpleNamespace
from test_sparse import Tiny


class TestDrift(TestCase):
    def test_first_kv(self):
        block = SimpleNamespace(tp_rmsnorm=False, scale_shift_table=torch.ones(1,6,2),
                                norm1=lambda x, shift, scale: x*(1+scale)+shift,
                                norm_k=lambda k: k/2, to_k=lambda h: (h*4, None),
                                to_v=lambda h: (h, None))
        x = torch.arange(12.).reshape(1,6,2)
        temb = torch.arange(12.).reshape(1,6,2)
        key, value = first_kv(block, x, temb)
        expected = x * torch.tensor([4.,5.]) + torch.tensor([1.,2.])
        torch.testing.assert_close(value, expected)
        torch.testing.assert_close(key, expected * 2)

    def test_distance(self):
        x = torch.zeros(1, 2, 2)
        torch.testing.assert_close(distance((x+3, x+4), (x,x)), torch.full((2,), 50**0.5))

    def test_decisions(self):
        with (Path(__file__).resolve().parents[1]/"experiment26/schedule.txt").open() as f:
            grid = [int(row["timestep"]) for row in csv.DictReader(f)]
        state = DriftCache(torch.tensor(grid)/1000, grid)
        model = Tiny()
        # Linear drift, two active positions. On step 5 skipped drift = 4
        # token increments vs 6 overall. At step 6 it reaches 8 vs 6.
        def kv(block, x, temb):
            return x.clone(), torch.zeros_like(x)

        with patch("drift.first_kv", side_effect=kv) as project, state.install(model, lambda: branch):
            for t in range(50):
                if t >= 4:
                    state.rate.zero_()
                    if t < 7:
                        state.rate[:2] = 1000
                x = torch.full((1,6,2), float(min(t, 7)))
                for branch in ("cond", "uncond"):
                    model(x, branch == "uncond")
                if t == 5:
                    self.assertTrue((state.last == t).all())
                    self.assertTrue((state.cached[0] == t).all())
                if t == 7:
                    self.assertEqual(state.rows[-1]["dynamic_full"], 1)
        self.assertEqual(project.call_count, 45)
        self.assertEqual(state.masks().sum(1).tolist(), [6]*4+[2,6,2,6]+[0]*40+[6,6])
        self.assertEqual([r["step"] for r in state.rows if r["dynamic_full"]], [6,8])
        self.assertEqual(state.rows[5]["proposed_fraction"], 2/6)

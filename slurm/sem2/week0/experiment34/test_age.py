import csv
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from age_cache import AgeCache, POLICIES
from test_sparse import Tiny


def verify(test, state):
    masks = state.masks()
    ages = np.zeros(state.n, dtype=int)
    for row, mask in zip(state.rows, masks):
        ages = (ages+1)*~mask
        test.assertAlmostEqual(ages.mean(), row["actual_age"])
        test.assertEqual(int(mask.sum()), row["active"])
        test.assertEqual(int(row["forced"]), int(row["step"] <= 4 or row["step"] >= 49))
        if row["override"]:
            test.assertTrue(mask.all())
            test.assertLess(row["proposed_fraction"], 1)


class Tests(unittest.TestCase):
    def test_live(self):
        with (Path(__file__).resolve().parents[1]/"experiment26/schedule.txt").open() as f:
            grid = [int(r["timestep"]) for r in csv.DictReader(f)]
        for policy in POLICIES:
            model = Tiny()
            state = AgeCache(torch.tensor(grid)/1000, grid, policy)
            with state.install(model, lambda: branch):
                for t in range(50):
                    if t >= 4:
                        state.rate.zero_()
                        state.rate[:3] = 1000.
                    for branch in ("cond","uncond"):
                        model(torch.full((1,6,2), t/100.), branch=="uncond")
            verify(self, state)
            fired = [r["step"] for r in state.rows if r["override"]]
            interval = {"age_0.5":2,"age_0.75":2,"age_1":3,"periodic_4":4}[policy]
            self.assertEqual(fired, list(range(4+interval,49,interval)))
            self.assertEqual(state.rows[4]["proposed_age"], .5)

    @unittest.skipUnless(os.getenv("STREET_NPZ"), "Optional dense replay")
    def test_street(self):
        with np.load(os.environ["STREET_NPZ"]) as z:
            e, s = z["cfg_mae"], z["sigmas"]
        x = torch.zeros(1,e.shape[1],1)
        for policy in POLICIES:
            state = AgeCache(s,(s.astype(float)*1000).astype(int),policy)
            for t in range(50):
                state.select(x)
                if t and state.active:
                    ids = state.ids.numpy() if state.ids is not None else np.arange(e.shape[1])
                    y = e[t*(t-1)//2 + state.last.numpy()[ids],ids]
                    delta = torch.from_numpy(y).view(1,-1,1)
                    state.pending = dict(cond=delta,uncond=delta)
                state.commit()
            verify(self,state)
            masks = state.masks()
            print(policy,round(masks.mean(),5),round(masks[8:15].mean(),5),
                  [r["step"] for r in state.rows if r["override"]])

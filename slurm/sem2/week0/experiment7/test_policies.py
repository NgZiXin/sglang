import csv
import json
from pathlib import Path
import tempfile
import unittest

import torch
import numpy as np

from compare import CASES, compare, montage, write
from policies import CoherenceCache, POLICIES, F4Cache, group_mask
from test_f4 import Tiny


def simulate(state, moving=False):
    net = Tiny()
    x = torch.zeros(1, 16, 2, dtype=torch.float64)
    delta = torch.ones_like(x)
    outputs = []
    masks = []
    with state.install(net, lambda: branch):
        for t in range(50):
            if moving:
                delta[:, t % 16] += .7
            for branch in ("cond", "uncond"):
                outputs.append(net(x, delta if branch == "cond" else delta*2, branch))
                if branch == "cond":
                    masks.append(None if state.ids is None else state.ids.tolist())
            assert int((t-state.last).max()) < state.max_age
    return masks, outputs


def cache(mode):
    return CoherenceCache(mode, 50, .19410858992198154, (2, 2, 4))


class Tests(unittest.TestCase):
    def test_control(self):
        old = F4Cache("f4_relative", 50, .19410858992198154, warmup=8)
        a, x = simulate(old, True)
        b, y = simulate(cache("control"), True)
        self.assertEqual(a, b)
        self.assertTrue(torch.equal(torch.stack(x), torch.stack(y)))

    def test_group(self):
        mask = torch.zeros(32760, dtype=torch.bool)
        mask[1559] = True
        mask[1560] = True
        ids = group_mask(mask, (21, 30, 52), 2).nonzero().flatten().tolist()
        self.assertEqual(ids, [1506, 1507, 1558, 1559, 1560, 1561, 1612, 1613])
        masks, _ = simulate(cache("spatial2x2"), True)
        self.assertEqual(masks[8], [8, 9, 12, 13])

    def test_age_and_period(self):
        for mode, interval in (("control", 10), ("age2", 2), ("age4", 4), ("periodic5", 5)):
            state = cache(mode)
            masks, _ = simulate(state)
            self.assertEqual([i for i, v in enumerate(masks, 1) if v is None],
                             list(range(1, 9))+list(range(8+interval, 49, interval))+[49, 50])
        self.assertEqual([r["step"] for r in state.rows if r["periodic"]], list(range(13, 49, 5)))
        p = cache("periodic5")
        masks, _ = simulate(p, True)
        self.assertEqual(masks[12], None)
        self.assertEqual(masks[13], [13])

    def test_report(self):
        import imageio.v2 as io
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for j, mode in enumerate(CASES):
                folder = root/mode
                folder.mkdir()
                if mode == "dense":
                    rows = [dict(step=i+1, active=16, padding=0) for i in range(50)]
                else:
                    state = cache(mode)
                    simulate(state, True)
                    rows = state.rows
                write(folder/"activity.csv", rows)
                active = sum(r["active"] for r in rows)/800
                work = sum((4+26*(r["active"]+r["padding"])/16)/30 for r in rows)/50
                metrics = dict(mode=mode, steps=50, tokens=16, front=4, blocks=30,
                               active_fraction=active, block_fraction=work, threshold=.194,
                               latent_rel_l1=0., warmup=8, tail=2)
                (folder/"metrics.json").write_text(json.dumps(metrics))
                perf = [dict(step=i, duration_ms=1) for i in range(50)]
                (folder/"perf.json").write_text(json.dumps(dict(denoise_steps_ms=perf)))
                with io.get_writer(str(folder/"video.mp4"), fps=16) as w:
                    for i in range(81):
                        w.append_data(np.full((32, 48, 3), 32*j+i, np.uint8))
            self.assertEqual(len(compare(root)), 6)
            montage(root)
            with io.get_reader(str(root/"comparison.mp4"), "ffmpeg") as reader:
                frames = [x for x in reader]
            self.assertEqual(len(frames), 81)
            self.assertEqual(frames[-1].shape, (64, 144, 3))
            for j in range(6):
                self.assertAlmostEqual(int(frames[-1][16+j//3*32,24+j%3*48,0]), 32*j+80, delta=6)


if __name__ == "__main__":
    unittest.main()

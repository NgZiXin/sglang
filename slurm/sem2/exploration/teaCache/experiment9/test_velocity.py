"""CPU regression test for experiments 7, 9 and 10."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment7.token_teacache_runner import TokenTeaCache as Endpoint
from experiment9.token_teacache_runner import TokenTeaCache as Fixed
from experiment10.token_teacache_runner import TokenTeaCache as Online


class VelocityTest(unittest.TestCase):
    def test_projection_path(self):
        for controller in (Endpoint, Fixed, Online):
            with self.subTest(controller=controller), tempfile.TemporaryDirectory() as tmp:
                cache = controller(steps=8, out_dir=Path(tmp))
                cache.n = 3
                cache.E = torch.zeros(3)
                cache.sens_start_step = 2
                cache.warmup_steps = 4
                cache.guidance_scale = 6
                cache.sens_combine = "cfg"
                cache.recalib_alpha = 1.0
                # 1->3 returns to its starting point. Step 4 is skipped at the
                # warmup boundary. Step 5 updates only two tokens. Step 6 resets.
                modes = ["full", "skip", "full", "skip", "partial", "full", "skip", "full"]
                for step, (mode, value) in enumerate(zip(modes, [10, 12, 10, 11, 9, 12, 13, 12]), 1):
                    cache.phase = "warmup" if step <= 4 else "selective"
                    cache.mode = mode
                    cache.active = {"full": 3, "partial": 2, "skip": 0}[mode]
                    cache.ids = torch.arange(cache.active) if mode != "full" else None
                    cache.delta_t = 0.5
                    for b, v in (("cond", value), ("uncond", 10)):
                        cache.branch = b
                        cache.pending[b] = {"ms": 0.0}
                        cache._on_projected(None, (), (torch.full((1, 3, 2), float(v)),))

                cache.save_outputs((1, 1, 3), 1)
                with np.load(Path(tmp) / "sensitivity.npz") as data:
                    weight = 6 / 11
                    warmup = 0 if controller is Endpoint else 4 / 10
                    np.testing.assert_allclose(data["s_raw"], warmup * weight, atol=1e-6)
                    if controller is Fixed:
                        self.assertEqual(data["recalib_steps"].size, 0)
                        np.testing.assert_allclose(cache.s.numpy(), warmup * weight, atol=1e-6)
                    else:
                        np.testing.assert_array_equal(data["recalib_prev_steps"], [3, 6])
                        np.testing.assert_array_equal(data["recalib_steps"], [6, 8])
                        expected = [2 / 15, 0] if controller is Endpoint else [6 / 15, 2 / 12]
                        for row, value in zip(data["recalib_s_raw"], expected):
                            np.testing.assert_allclose(row, value * weight, atol=1e-6)


if __name__ == "__main__":
    unittest.main()

"""CPU checks: python slurm/sem2/hsa/hsa25_40step_schedule/test_hsa.py."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hsa import ScheduleState, FULL_STEPS, shared

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsa50.test_hsa import Scheduler, TinyWan


class TestSchedule(unittest.TestCase):
    def state(self, tokens):
        with redirect_stdout(io.StringIO()):
            return ScheduleState("step-random", 42, tokens)

    def test_full_steps_match_requested_schedule(self):
        self.assertEqual(FULL_STEPS, {0, 2, 8, 16, 24, 32, 36, 38})
        state = self.state(160)
        counts = []
        for step in range(40):
            state.step = step
            selected = state.select_active("cpu")
            counts.append(160 if selected is None else selected.numel())
        self.assertEqual({i for i, n in enumerate(counts) if n == 160}, FULL_STEPS)
        self.assertEqual(counts.count(10), 32)
        self.assertEqual(sum(counts) / (40 * 160), 0.25)
        # Odd steps in the first/last four still run the 6.25% subset.
        for step in (1, 3, 37, 39):
            self.assertEqual(counts[step], 10)

    def test_off_mode_computes_every_token_at_every_step(self):
        state = ScheduleState("off", 42, 160)
        for step in range(40):
            state.step = step
            self.assertIsNone(state.select_active("cpu"))

    def test_seeded_masks_are_shared_per_step_and_rounding_is_bounded(self):
        before = torch.random.get_rng_state().clone()
        a, b = self.state(101), self.state(101)
        actual = 0
        previous = None
        for step in range(40):
            a.step = b.step = step
            left, right = a.select_active("cpu"), b.select_active("cpu")
            if left is None:
                self.assertIsNone(right)
                actual += 101
                continue
            torch.testing.assert_close(left, right)
            torch.testing.assert_close(left, a.select_active("cpu"))
            self.assertEqual(left.unique().numel(), a.partial_count)
            if previous is not None:
                self.assertFalse(torch.equal(left, previous))
            previous = left.clone()
            actual += left.numel()
        self.assertGreaterEqual(actual, 1010)
        self.assertLess(actual, 1010 + 32)
        torch.testing.assert_close(before, torch.random.get_rng_state())

    @torch.no_grad()
    def test_complete_request_and_cleanup(self):
        class Stage:
            def __init__(self):
                self.transformer = TinyWan()

            def _denoise(self, batch, args):
                for step in range(40):
                    batch.is_cfg_negative = False
                    positive = self.transformer(batch.latents)
                    batch.is_cfg_negative = True
                    negative = self.transformer(batch.latents + 1)
                    velocity = negative + 6 * (positive - negative)
                    batch.latents = batch.scheduler.step(velocity, step, batch.latents)[
                        0
                    ]
                return batch

        batch = SimpleNamespace(
            is_warmup=False,
            seed=42,
            scheduler=Scheduler(),
            latents=torch.randn(1, 1, 1, 4, 32),
        )
        stage = Stage()
        logs = io.StringIO()
        name = "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising"
        with (
            patch.dict(sys.modules, {name: SimpleNamespace(DenoisingStage=Stage)}),
            patch.object(shared, "HSAState", ScheduleState),
            patch.object(shared, "validate"),
            redirect_stdout(logs),
        ):
            shared.install_hsa("step-random")
            stage._denoise(batch, None)
        self.assertIn("fraction of 40-step reference=0.250000", logs.getvalue())
        self.assertTrue(torch.isfinite(batch.latents).all())
        self.assertNotIn("step", batch.scheduler.__dict__)
        for module in stage.transformer.modules():
            self.assertFalse(module._forward_pre_hooks)
            self.assertFalse(module._forward_hooks)

    def test_invalid_mode_or_step_count(self):
        for mode, steps in (("dynamic", 40), ("random", 40), ("step-random", 20)):
            with self.assertRaises(ValueError):
                ScheduleState(mode, 42, 160, num_steps=steps)


if __name__ == "__main__":
    unittest.main()

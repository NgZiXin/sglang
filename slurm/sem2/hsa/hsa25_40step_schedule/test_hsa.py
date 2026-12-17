"""CPU checks: python slurm/sem2/hsa/hsa25_40step_schedule/test_hsa.py."""

import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hsa import SweepState, full_step_indices, shared

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsa50.test_hsa import Scheduler, TinyWan


class TestSweep(unittest.TestCase):
    def state(self, full, tokens):
        with patch.dict(os.environ, {"HSA_FULL_STEPS": str(full)}), redirect_stdout(
            io.StringIO()
        ):
            return SweepState("step-random", 42, tokens)

    def test_full_steps_are_uniform_with_fixed_boundaries(self):
        for total in range(5, 10):
            full = full_step_indices(total)
            self.assertEqual(len(full), total)
            self.assertTrue({0, 1, 38, 39} <= full)
            anchors = sorted(full - {0, 39})
            gaps = [b - a for a, b in zip(anchors, anchors[1:])]
            self.assertLessEqual(max(gaps) - min(gaps), 1)
        self.assertEqual(full_step_indices(6), {0, 1, 13, 26, 38, 39})

    def test_budget_is_25_percent_for_every_configuration(self):
        for total in range(5, 10):
            tokens = 12 * (40 - total)
            state = self.state(total, tokens)
            counts = []
            for step in range(40):
                state.step = step
                selected = state.select_active("cpu")
                counts.append(tokens if selected is None else selected.numel())
            self.assertEqual(counts.count(tokens), total)
            self.assertEqual(sum(counts) / (40 * tokens), 0.25)

    def test_seeded_masks_are_shared_per_step_and_rounding_is_bounded(self):
        before = torch.random.get_rng_state().clone()
        for total in range(5, 10):
            a, b = self.state(total, 101), self.state(total, 101)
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
            self.assertLess(actual, 1010 + 40 - total)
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
            latents=torch.randn(1, 1, 1, 4, 34),
        )
        stage = Stage()
        logs = io.StringIO()
        name = "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising"
        with (
            patch.dict(sys.modules, {name: SimpleNamespace(DenoisingStage=Stage)}),
            patch.dict(os.environ, {"HSA_FULL_STEPS": "6"}),
            patch.object(shared, "HSAState", SweepState),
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

    def test_invalid_full_step_counts(self):
        for count in (0, 4, 10, 40):
            with self.assertRaises(ValueError):
                full_step_indices(count)


if __name__ == "__main__":
    unittest.main()

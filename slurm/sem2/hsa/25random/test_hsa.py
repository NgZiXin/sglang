"""CPU tests: python slurm/sem2/hsa/25random/test_hsa.py."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsa50.hsa import HSAState, install_hsa
from hsa50.test_hsa import Scheduler, TinyWan, patchify


class TestStepRandom(unittest.TestCase):
    @torch.no_grad()
    def test_full_request_uses_new_schedule(self):
        class Stage:
            def __init__(self):
                self.transformer = TinyWan()

            def _denoise(self, batch, args):
                for step in range(20):
                    batch.is_cfg_negative = False
                    positive = self.transformer(batch.latents)
                    batch.is_cfg_negative = True
                    negative = self.transformer(batch.latents + 1)
                    velocity = negative + 6 * (positive - negative)
                    batch.latents = batch.scheduler.step(velocity, step, batch.latents)[
                        0
                    ]
                return batch

        stage = Stage()
        batch = SimpleNamespace(
            is_warmup=False,
            seed=42,
            scheduler=Scheduler(20),
            latents=torch.randn(1, 1, 1, 4, 12),
        )
        logs = io.StringIO()
        name = "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising"
        with (
            patch.dict(sys.modules, {name: SimpleNamespace(DenoisingStage=Stage)}),
            patch("hsa50.hsa.validate"),
            redirect_stdout(logs),
        ):
            install_hsa("step-random", num_steps=20)
            stage._denoise(batch, None)
        self.assertIn("fraction of 40-step reference=0.250000", logs.getvalue())
        self.assertTrue(torch.isfinite(batch.latents).all())
        self.assertNotIn("step", batch.scheduler.__dict__)
        for module in stage.transformer.modules():
            self.assertFalse(module._forward_pre_hooks)
            self.assertFalse(module._forward_hooks)

    def test_schedule_and_total_compute(self):
        state = HSAState("step-random", 42, 108, num_steps=20)
        counts = []
        for step in range(20):
            state.step = step
            active = state.select_active("cpu")
            counts.append(108 if active is None else active.numel())
        full_steps = {0, 1, 4, 8, 12, 16, 18, 19}
        self.assertEqual(
            {i for i, count in enumerate(counts) if count == 108}, full_steps
        )
        self.assertEqual(counts.count(18), 12)
        self.assertEqual(sum(counts) / 4320, 0.25)

    def test_resampling_reproducibility_and_rng_isolation(self):
        rng = torch.random.get_rng_state().clone()
        a, b = (HSAState("step-random", 42, 108, num_steps=20) for _ in range(2))
        previous = None
        for step in (i for i in range(2, 18) if i % 4):
            a.step = b.step = step
            selected = a.select_active("cpu")
            torch.testing.assert_close(selected, b.select_active("cpu"))
            torch.testing.assert_close(selected, a.select_active("cpu"))
            self.assertEqual(selected.unique().numel(), 18)
            if previous is not None:
                self.assertFalse(torch.equal(selected, previous))
            previous = selected.clone()
        torch.testing.assert_close(rng, torch.random.get_rng_state())

    def test_rounding_odd_token_counts(self):
        state = HSAState("step-random", 42, 101, num_steps=20)
        state.step = 5
        self.assertEqual(state.select_active("cpu").numel(), 17)

    @torch.no_grad()
    def test_cfg_shares_subset_and_skipped_velocities_stay_cached(self):
        model = TinyWan()
        state = HSAState("step-random", 42, 10, num_steps=20)
        latent = torch.randn(1, 1, 1, 4, 10)
        branch = False
        with state.hooks(model, lambda: branch):
            positive = patchify(model(latent)).clone()
            branch = True
            negative = patchify(model(latent + 1)).clone()
            for step in (5, 6):
                state.step = step
                branch = False
                output = patchify(model(latent + 2)).clone()
                active = state.active.clone()
                self.assertEqual(state.observed_count, 2)
                skipped = torch.ones(10, dtype=torch.bool)
                skipped[active] = False
                torch.testing.assert_close(output[:, skipped], positive[:, skipped])
                positive = output
                branch = True
                output = patchify(model(latent + 3)).clone()
                torch.testing.assert_close(state.active, active)
                torch.testing.assert_close(output[:, skipped], negative[:, skipped])
                negative = output
            for step in (8, 18):
                state.step = step
                model(latent)
                self.assertIsNone(state.active)
                self.assertEqual(state.observed_count, 10)
        self.assertFalse(state.cache)
        for module in model.modules():
            self.assertFalse(module._forward_pre_hooks)
            self.assertFalse(module._forward_hooks)


if __name__ == "__main__":
    unittest.main()

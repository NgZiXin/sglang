#!/usr/bin/env python3
"""Run CPU checks with ``python test_hsa.py`` (requires PyTorch only).

On the cluster, ``HSA_RUN_GPU_TESTS=1 python test_hsa.py`` also verifies the
hooks against the real loaded Wan forward on every CFG call of a 20-step run.
It uses five frames at 480p and the normal checkpoint/cache; no video is saved.
"""

import copy
import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hsaFrames.hsa25_rebalance.hsa import (
    HSAState, euler_step, install_hsa, patchify, temporal_motion_scores,
)


class Attention(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)


class Projection(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = Attention()
        self.ffn = nn.Linear(4, 4)
        self.positions = None

    def forward(self, hidden, context, temb, freqs, rope_cos_sin_cache=None):
        self.positions = (freqs, rope_cos_sin_cache)
        q = (hidden * freqs[0] + freqs[1]).unsqueeze(2)
        return self.ffn(hidden + self.attn1(q, q, hidden.unsqueeze(2)).squeeze(2))


class TinyWan(nn.Module):
    """CPU fixture with Wan's block, RoPE, projection, and unpatchify interfaces."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])
        self.proj_out = Projection(4, 4)

    def forward(self, latent):
        hidden = patchify(latent)
        n = hidden.shape[1]
        cos = torch.arange(n, dtype=latent.dtype).unsqueeze(1) / n
        sin = 1 - cos
        rope = torch.cat((cos, sin), dim=-1)
        for block in self.blocks:
            hidden = block(hidden, None, None, (cos, sin), rope_cos_sin_cache=rope)
        velocity, _ = self.proj_out(hidden)
        return unpatchify(velocity, latent.shape)


def unpatchify(tokens, shape):
    b, c, f, h, w = shape
    return (
        tokens.reshape(b, f, h // 2, w // 2, 2, 2, c)
        .permute(0, 6, 1, 2, 4, 3, 5)
        .reshape(shape)
    )


class Scheduler:
    def __init__(self, num_steps=20):
        self.sigmas = torch.linspace(1, 0, num_steps + 1)
        self._step_index = None

    @property
    def step_index(self):
        return self._step_index

    def _init_step_index(self, timestep):
        self._step_index = int(timestep)

    def step(self, *args, **kwargs):
        return euler_step(self, *args, **kwargs)


class TestHSA(unittest.TestCase):
    num_steps = 20
    entrypoint = Path(__file__).resolve()

    def state(self, mode, seed, token_count):
        return HSAState(mode, seed, token_count, 1, num_steps=self.num_steps)

    def setUp(self):
        torch.manual_seed(7)

    def test_schedule_and_compute_fraction(self):
        state = self.state("random", 42, 100)
        counts = []
        for i in range(self.num_steps):
            state.step = i
            counts.append(100 if state.full_step() else state.baseline.numel())
        expected_full = (
            {0, 1, 2, 3, 4, 8, 12, 16, 20, 24, 28, 32, 36, 37, 38, 39}
            if self.num_steps == 40
            else {0, 1, 4, 8, 12, 16, 18, 19}
        )
        self.assertEqual(
            {i for i, count in enumerate(counts) if count == 100}, expected_full
        )
        self.assertAlmostEqual(sum(counts) / (self.num_steps * 100), 0.496)
        self.assertAlmostEqual(
            sum(counts) / 4000, 0.496 if self.num_steps == 40 else 0.248
        )
        self.assertEqual(self.state("random", 42, 101).baseline.numel(), 17)

    def test_random_does_not_consume_diffusion_rng(self):
        before = torch.random.get_rng_state().clone()
        first = self.state("random", 42, 100).baseline
        second = self.state("random", 42, 100).baseline
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(before, torch.random.get_rng_state())
        self.assertFalse(torch.equal(first, self.state("random", 43, 100).baseline))

    def test_patch_layout_roundtrip(self):
        latent = torch.arange(2 * 3 * 2 * 4 * 6).reshape(2, 3, 2, 4, 6)
        torch.testing.assert_close(unpatchify(patchify(latent), latent.shape), latent)

    def test_cache_updates_and_branch_isolation(self):
        state = self.state("random", 42, 10)
        original = torch.randn(1, 10, 4)
        untouched = original.clone()
        state.update((0, False), original)
        state.update((0, True), original + 10)
        state.active = state.baseline
        fresh = torch.zeros(1, 2, 4)
        mixed = state.update((0, False), fresh)
        expected = original.clone()
        expected[:, state.active] = fresh
        torch.testing.assert_close(mixed, expected)
        torch.testing.assert_close(state.cache[(0, True)], original + 10)
        torch.testing.assert_close(original, untouched)

    def test_partial_attention_matches_dense_reference(self):
        state = self.state("random", 42, 10)
        state.active = None
        q, k, v = (torch.randn(1, 10, 2, 4) for _ in range(3))
        state.update("k", k)
        state.update("v", v)
        state.active = state.baseline
        fresh_k, fresh_v = (torch.randn(1, 2, 2, 4) for _ in range(2))
        mixed_k, mixed_v = k.clone(), v.clone()
        mixed_k[:, state.active], mixed_v[:, state.active] = fresh_k, fresh_v
        expected = Attention()(q, mixed_k, mixed_v)[:, state.active]
        actual = Attention()(
            q[:, state.active], state.update("k", fresh_k), state.update("v", fresh_v)
        )
        torch.testing.assert_close(actual, expected)

    @torch.no_grad()
    def test_hooks_keep_partial_blocks_compact_and_restore_output(self):
        model = TinyWan()
        branch = False
        state = self.state("random", 42, 10)
        latent = torch.randn(1, 1, 10, 2, 2)
        with state.hooks(model, lambda: branch):
            positive = patchify(model(latent)).clone()
            branch = True
            negative = patchify(model(latent + 5)).clone()
            branch = False
            state.step = 5
            output = model(latent + 1)
            self.assertEqual(output.shape, latent.shape)
            self.assertEqual(state.observed_count, 2)
            for block in model.blocks:
                freqs, rope = block.positions
                self.assertEqual(freqs[0].shape[0], 2)
                torch.testing.assert_close(freqs[0][:, 0], state.baseline.float() / 10)
                torch.testing.assert_close(rope[:, :1], freqs[0])
            skipped = torch.ones(10, dtype=torch.bool)
            skipped[state.baseline] = False
            torch.testing.assert_close(
                patchify(output)[:, skipped], positive[:, skipped]
            )
            torch.testing.assert_close(
                state.cache[(model.proj_out, True, "velocity")], negative
            )
        self.assertFalse(state.cache)

    @torch.no_grad()
    def test_full_active_hooks_preserve_forward_and_euler_trajectory(self):
        plain = TinyWan()
        hooked = copy.deepcopy(plain)
        left = torch.randn(1, 1, 10, 2, 2)
        right = left.clone()
        a, b = Scheduler(self.num_steps), Scheduler(self.num_steps)
        state = self.state("off", 42, 10)
        with state.hooks(hooked, lambda: False):
            for i in range(self.num_steps):
                state.step = i
                v_left, v_right = plain(left), hooked(right)
                torch.testing.assert_close(v_left, v_right, rtol=0, atol=0)
                expected = (
                    left.float() + (a.sigmas[i + 1] - a.sigmas[i]) * v_left.float()
                ).to(v_left.dtype)
                left = euler_step(a, v_left, i, left)[0]
                right = euler_step(b, v_right, i, right)[0]
                torch.testing.assert_close(left, expected, rtol=0, atol=0)
                torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertEqual(a.step_index, self.num_steps)

    def test_euler_upcasts_then_restores_dtype(self):
        scheduler = Scheduler(self.num_steps)
        velocity = torch.tensor([0.37], dtype=torch.bfloat16)
        sample = torch.tensor([1.1], dtype=torch.bfloat16)
        expected = (
            sample.float()
            + (scheduler.sigmas[1] - scheduler.sigmas[0]) * velocity.float()
        ).to(velocity.dtype)
        actual = euler_step(scheduler, velocity, 0, sample)[0]
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_cleanup_after_failure_and_next_request(self):
        model = TinyWan()
        state = self.state("random", 42, 10)
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with state.hooks(model, lambda: False):
                model(torch.randn(1, 1, 10, 2, 2))
                raise RuntimeError("injected")
        self.assertFalse(state.cache)
        for module in model.modules():
            self.assertFalse(module._forward_pre_hooks)
            self.assertFalse(module._forward_hooks)
        next_state = self.state("random", 42, 10)
        self.assertEqual(next_state.step, 0)
        self.assertIsNone(next_state.previous)
        with next_state.hooks(model, lambda: False):
            model(torch.randn(1, 1, 10, 2, 2))
        self.assertFalse(next_state.cache)

    @torch.no_grad()
    def test_request_wrapper_restores_scheduler_and_resets_after_warmup_and_failure(
        self,
    ):
        modes = ("dynamic", "motion", "random")
        for mode in modes:
            class Stage:
                def __init__(self):
                    self.transformer = TinyWan()

                def _denoise(self, batch, args):
                    batch.scheduler._step_index = None
                    for i in range(batch.num_inference_steps):
                        batch.is_cfg_negative = False
                        positive = self.transformer(batch.latents)
                        batch.is_cfg_negative = True
                        negative = self.transformer(batch.latents + 1)
                        if batch.fail:
                            raise RuntimeError("injected request failure")
                        velocity = negative + 3 * (positive - negative)
                        batch.latents = batch.scheduler.step(velocity, i, batch.latents)[0]
                    return batch

            stage = Stage()
            initial = torch.randn(1, 1, 10, 4, 6)

            def request(warmup=False, fail=False):
                return SimpleNamespace(
                    is_warmup=warmup,
                    scheduler=Scheduler(self.num_steps),
                    seed=[42],
                    latents=initial.clone(),
                    num_inference_steps=2 if warmup else self.num_steps,
                    is_cfg_negative=False,
                    fail=fail,
                )

            module_name = "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising"
            with (
                patch.dict(
                    sys.modules, {module_name: SimpleNamespace(DenoisingStage=Stage)}
                ),
                patch("hsaFrames.hsa25_rebalance.hsa.validate"),
                redirect_stdout(io.StringIO()),
            ):
                install_hsa(
                    mode,
                    num_steps=self.num_steps,
                )
                wrapper = Stage._denoise
                install_hsa(
                    mode,
                    num_steps=self.num_steps,
                )
                self.assertIs(Stage._denoise, wrapper)
                with self.assertRaisesRegex(ValueError, "separate process"):
                    install_hsa("off", num_steps=self.num_steps)
                stage._denoise(request(warmup=True), None)
                failed = request(fail=True)
                with self.assertRaisesRegex(RuntimeError, "injected request failure"):
                    stage._denoise(failed, None)
                self.assertNotIn("step", failed.scheduler.__dict__)
                first, second = request(), request()
                stage._denoise(first, None)
                stage._denoise(second, None)
                torch.testing.assert_close(first.latents, second.latents, rtol=0, atol=0)
                self.assertNotIn("step", first.scheduler.__dict__)
                self.assertIs(first.scheduler.step.__func__, Scheduler.step)
            for module in stage.transformer.modules():
                self.assertFalse(module._forward_pre_hooks)
                self.assertFalse(module._forward_hooks)

    @unittest.skipUnless(
        os.environ.get("HSA_RUN_GPU_TESTS") == "1", "opt-in real Wan GPU check"
    )
    def test_real_wan_full_active_forward(self):
        env = {**os.environ, "HSA_VERIFY_WAN_WORKER": "1"}
        run = subprocess.run(
            [
                sys.executable,
                str(self.entrypoint),
                "generate",
                "--model-path",
                "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "--prompt",
                "a dog running happily",
                "--seed",
                "42",
                "--height",
                "480",
                "--width",
                "832",
                "--num-frames",
                "5",
                "--num-inference-steps",
                str(self.num_steps),
                "--attention-backend",
                "fa",
                "--enable-torch-compile",
                "false",
                "--enable-breakable-cuda-graph",
                "false",
                "--dit-cpu-offload",
                "false",
                "--dit-layerwise-offload",
                "false",
            ],
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=1800,
        )
        self.assertEqual(run.returncode, 0, run.stdout[-10000:])
        self.assertIn("Real Wan full-active forward parity passed", run.stdout)



class TestFrameRebalance(unittest.TestCase):
    def state(self, mode, frames=10, spatial=2, seed=42):
        return HSAState(mode, seed, frames, spatial)

    def test_dynamic_uses_latest_two_full_steps_and_complete_frames(self):
        state = self.state("dynamic")
        tokens = torch.ones(1, 20, 4)
        state.observe(unpatchify(tokens, (1, 1, 10, 2, 4)))
        self.assertIsNone(state.baseline)
        state.step = 1
        tokens[:, 14:16] = 3
        tokens[:, 18:20] = 5
        state.observe(unpatchify(tokens, (1, 1, 10, 2, 4)))
        self.assertEqual(state.baseline_frames.tolist(), [7, 9])
        self.assertEqual(state.baseline.tolist(), [14, 15, 18, 19])
        previous = state.previous.clone()
        state.step = 2
        state.observe(torch.zeros(1, 1, 10, 2, 4))
        torch.testing.assert_close(state.previous, previous)
        self.assertEqual(state.baseline_frames.tolist(), [7, 9])
        state.step = 4
        # The new full prediction changes only frames 1 and 2. A comparison
        # against the initial prediction would still include frames 7 and 9.
        tokens[:, 2:4] = 4
        tokens[:, 4:6] = 6
        state.observe(unpatchify(tokens, (1, 1, 10, 2, 4)))
        self.assertEqual(state.baseline_frames.tolist(), [1, 2])
        self.assertEqual(state.rebalance_steps, [1, 4])
        self.assertEqual(state.allocation_history[0][1].tolist(), [7, 9])
        self.assertEqual(state.allocation_history[1][1].tolist(), [1, 2])

    def test_dynamic_scores_ratio_of_whole_frame_l1_norms(self):
        state = self.state("dynamic")
        tokens = torch.ones(1, 20, 4)
        tokens[:, 15] = 1000
        tokens[:, :2] = 0
        state.observe(unpatchify(tokens, (1, 1, 10, 2, 4)))
        tokens[:, 14] = 11
        tokens[:, 16:18] = 2
        tokens[:, 18:20] = 3
        state.step = 1
        state.observe(unpatchify(tokens, (1, 1, 10, 2, 4)))
        self.assertEqual(state.baseline_frames.tolist(), [8, 9])

    def test_motion_rebalances_from_clean_estimates_only_on_full_steps(self):
        state = self.state("motion")
        velocity = torch.full((1, 1, 10, 2, 4), 100.0)
        velocity[:, :, 2:4] = -100
        first = torch.ones_like(velocity)
        first[:, :, 7:] = -1
        state.observe(velocity, first + 0.75 * velocity, 0.75)
        self.assertEqual(state.baseline_frames.tolist(), [0, 7])
        torch.testing.assert_close(state.motion_scores, temporal_motion_scores(first)[0])
        scores = state.motion_scores.clone()
        second = torch.ones_like(velocity)
        second[:, :, 3:] = -1
        state.step = 2
        state.observe(velocity, second + 0.5 * velocity, 0.5)
        self.assertEqual(state.baseline_frames.tolist(), [0, 7])
        torch.testing.assert_close(state.motion_scores, scores)
        state.step = 4
        state.observe(velocity, second + 0.5 * velocity, 0.5)
        self.assertEqual(state.baseline_frames.tolist(), [0, 3])
        self.assertEqual(state.baseline.tolist(), [0, 1, 6, 7])
        self.assertEqual(state.rebalance_steps, [0, 4])

    def test_motion_equation_boundaries_and_zero_scores(self):
        latent = torch.tensor([3.0, 4.0, -4.0, -4.0]).reshape(1, 1, 4, 1, 1)
        torch.testing.assert_close(
            temporal_motion_scores(latent), torch.tensor([[1/7, 1/7, 1.0, 0.0]])
        )
        state = self.state("motion", frames=21, spatial=1)
        zero = torch.zeros(1, 1, 21, 2, 2)
        state.observe(zero, zero, 0.5)
        self.assertEqual(state.baseline_frames.tolist(), [0, 1, 2, 3])
        self.assertTrue(torch.isfinite(state.motion_scores).all())

    def test_random_full_step_resampling_is_seeded_and_rng_isolated(self):
        before = torch.random.get_rng_state().clone()
        states = [self.state("random", frames=100, spatial=1) for _ in range(2)]
        previous = states[0].baseline.clone()
        for step in range(20):
            for state in states:
                state.step = step
                state.observe(torch.ones(1, 1, 100, 2, 2))
            torch.testing.assert_close(states[0].baseline, states[1].baseline)
            if states[0].full_step():
                self.assertFalse(torch.equal(states[0].baseline, previous))
            else:
                torch.testing.assert_close(states[0].baseline, previous)
            self.assertEqual(states[0].baseline_frames.numel(), 16)
            previous = states[0].baseline.clone()
        self.assertEqual(states[0].rebalance_steps, [0, 1, 4, 8, 12, 16, 18, 19])
        torch.testing.assert_close(before, torch.random.get_rng_state())

    def test_all_modes_keep_exact_schedule_and_budget(self):
        for mode in ("off", "dynamic", "random", "motion"):
            state = self.state(mode, frames=21, spatial=6)
            counts = []
            for step in range(20):
                state.step = step
                active = state.select_active("cpu")
                counts.append(126 if active is None else active.numel())
                sample = torch.ones(1, 1, 21, 4, 6)
                state.observe(sample * (1 + step), sample, 1 - step / 20)
                if state.baseline is not None:
                    expected = (state.baseline_frames[:, None] * 6 + torch.arange(6)).flatten()
                    torch.testing.assert_close(state.baseline, expected)
            if mode == "off":
                self.assertEqual(counts, [126] * 20)
                self.assertEqual(state.rebalance_steps, [])
            else:
                self.assertEqual([i for i, n in enumerate(counts) if n == 126],
                                 [0, 1, 4, 8, 12, 16, 18, 19])
                self.assertAlmostEqual(sum(counts) / (40 * 126), 9 / 35)
                expected_steps = [0, 1, 4, 8, 12, 16, 18, 19]
                if mode == "dynamic":
                    expected_steps = expected_steps[1:]
                self.assertEqual(state.rebalance_steps, expected_steps)

    @torch.no_grad()
    def test_new_selection_after_full_refresh_preserves_dense_cfg_caches(self):
        model = TinyWan()
        state = self.state("motion", spatial=6)
        latent = torch.randn(1, 1, 10, 4, 6)
        branch = False
        with state.hooks(model, lambda: branch):
            for full_step, boundary in ((0, 7), (4, 3)):
                state.step = full_step
                branch = False
                positive = patchify(model(latent + full_step)).clone()
                branch = True
                negative = patchify(model(latent + full_step + 5)).clone()
                clean = torch.ones_like(latent)
                clean[:, :, boundary:] = -1
                state.observe(torch.zeros_like(latent), clean, 0.5)
                state.step = full_step + 2 if full_step == 0 else full_step + 1
                branch = False
                output = patchify(model(latent + 10))
                skipped = torch.ones(60, dtype=torch.bool)
                skipped[state.baseline] = False
                torch.testing.assert_close(output[:, skipped], positive[:, skipped])
                torch.testing.assert_close(state.cache[(model.proj_out, True, "velocity")], negative)
                self.assertEqual(state.observed_count, 12)
                self.assertEqual(state.baseline_frames.tolist(), [0, boundary])
                for block in model.blocks:
                    freqs, rope = block.positions
                    torch.testing.assert_close(freqs[0][:, 0], state.baseline.float() / 60)
                    self.assertEqual(rope.shape[0], 12)
        self.assertFalse(state.cache)

    def test_invalid_inputs_and_single_frame(self):
        for mode in ("dynamic", "motion", "random", "off"):
            state = self.state(mode, frames=1, spatial=1)
            sample = torch.ones(1, 1, 1, 2, 2)
            for step in range(20):
                state.step = step
                active = state.select_active("cpu")
                self.assertEqual(1 if active is None else active.numel(), 1)
                state.observe(sample, sample, 0.5)
        with self.assertRaises(ValueError):
            HSAState("dynamic", 42, 10, 2, num_steps=40)
        state = self.state("motion")
        with self.assertRaisesRegex(ValueError, "current sample and sigma"):
            state.observe(torch.ones(1, 1, 10, 2, 4))
        with self.assertRaisesRegex(ValueError, "spatial token grid"):
            state.observe(torch.ones(1, 1, 10, 2, 2))
        bad = torch.full((1, 1, 10, 2, 4), float("nan"))
        with self.assertRaisesRegex(RuntimeError, "Nonfinite temporal motion"):
            state.observe(bad, bad, 0.5)

    def test_cli_and_spawned_worker_modes(self):
        import runpy
        from hsaFrames.hsa25_rebalance import hsa as experiment
        for mode in (None, "off", "dynamic", "random", "motion"):
            args = [] if mode is None else ["--hsa-mode", mode]
            expected = mode or "dynamic"
            with (
                patch.object(sys, "argv", ["hsa.py", "generate", *args]),
                patch.dict(os.environ),
                patch.object(experiment, "install_hsa") as install,
                patch.dict(sys.modules, {"sglang.cli.main": SimpleNamespace(main=lambda: None)}),
            ):
                experiment.main()
                install.assert_called_once_with(expected, num_steps=20)
                self.assertEqual(os.environ["HSA_FRAMES_REBALANCE_MODE"], expected)
                self.assertEqual(sys.argv, ["hsa.py", "generate"])
            # runpy executes a fresh entry-point namespace; it imports no install
            # alias, so mock the diffusion stage rather than experiment.install_hsa.
            class Stage:
                def _denoise(self, batch, args):
                    pass
            module = "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising"
            with (
                patch.dict(sys.modules, {module: SimpleNamespace(DenoisingStage=Stage)}),
                patch.dict(os.environ, {"HSA_FRAMES_REBALANCE_MODE": expected}, clear=True),
            ):
                runpy.run_path(str(Path(__file__).with_name("hsa.py")), run_name="__mp_main__")
                self.assertEqual(Stage._denoise._hsa_steps, 20)
                self.assertEqual(Stage._denoise._hsa_frames_mode, f"rebalance:{expected}")

    def test_fixed_and_rebalanced_presets_cannot_mix(self):
        from hsaFrames.hsa50 import hsa as fixed
        module = "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising"
        for installers in ((fixed.install_hsa, install_hsa), (install_hsa, fixed.install_hsa)):
            class Stage:
                def _denoise(self, batch, args):
                    pass
            with patch.dict(sys.modules, {module: SimpleNamespace(DenoisingStage=Stage)}):
                installers[0]("random", num_steps=20)
                with self.assertRaisesRegex(ValueError, "separate process"):
                    installers[1]("random", num_steps=20)


def install_wan_verification(num_steps=20):
    """Exercise the actual loaded Wan forward without loading another checkpoint."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
        DenoisingStage,
    )

    original = DenoisingStage._denoise

    def denoise(stage, batch, args):
        if batch.is_warmup:
            return original(stage, batch, args)
        model = stage.transformer
        forward = model.forward
        calls = 0
        _, _, f, h, w = batch.latents.shape
        state = HSAState("off", 42, f, (h // 2) * (w // 2), num_steps=num_steps)

        def check_forward(*inputs, **kwargs):
            nonlocal calls
            reference = forward(*inputs, **kwargs)
            with state.hooks(model, lambda: batch.is_cfg_negative):
                actual = forward(*inputs, **kwargs)
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            calls += 1
            return reference

        model.forward = check_forward
        try:
            result = original(stage, batch, args)
            if calls != num_steps * (2 if batch.do_classifier_free_guidance else 1):
                raise AssertionError(f"Unexpected real Wan forward count: {calls}")
            print("Real Wan full-active forward parity passed", flush=True)
            return result
        finally:
            del model.forward

    DenoisingStage._denoise = denoise
    install_hsa("off", num_steps=num_steps)


if __name__ == "__mp_main__" and os.environ.get("HSA_VERIFY_WAN_WORKER") == "1":
    install_wan_verification()

if __name__ == "__main__":
    if os.environ.get("HSA_VERIFY_WAN_WORKER") == "1":
        install_wan_verification()
        from sglang.cli.main import main

        main()
    else:
        unittest.main()

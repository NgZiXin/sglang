#!/usr/bin/env python3
"""Run CPU checks with ``python test_hsa.py`` (requires PyTorch only).

On the cluster, ``HSA_RUN_GPU_TESTS=1 python test_hsa.py`` also verifies the
hooks against the real loaded Wan forward on every CFG call of a 40-step run.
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
from hsaFrames.hsa50.hsa import (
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
    def __init__(self, num_steps=40):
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
    num_steps = 40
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

    def test_dynamic_ranking_and_zero_denominator(self):
        if self.num_steps == 20:
            with self.assertRaisesRegex(ValueError, "HSA-25"):
                self.state("dynamic", 42, 10)
            return
        state = self.state("dynamic", 42, 10)
        for i in range(4):
            tokens = torch.ones(1, 10, 4)
            tokens[:, 7] = 1 + i
            tokens[:, 9] = 1 + i * 2
            tokens[:, 0] = 0
            state.step = i
            state.observe(unpatchify(tokens, (1, 1, 10, 2, 2)))
        self.assertEqual(state.baseline.tolist(), [7, 9])
        baseline = state.baseline.clone()
        state.step = 10
        state.observe(torch.randn(1, 1, 10, 2, 2))
        torch.testing.assert_close(state.baseline, baseline)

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
        modes = ("random",) if self.num_steps == 20 else ("dynamic", "motion", "random")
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
                patch("hsaFrames.hsa50.hsa.validate"),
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



class TestFrameAllocation(unittest.TestCase):
    def test_temporal_motion_formula_and_boundary(self):
        latent = torch.tensor([[[[[3.0]], [[4.0]], [[-4.0]], [[-4.0]]]]])
        actual = temporal_motion_scores(latent)
        expected = torch.tensor([[1 / (7 + 1e-8), 1 / (7 + 1e-8),
                                  8 / (8 + 1e-8), 0]])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            temporal_motion_scores(torch.zeros(1, 2, 4, 2, 2)), torch.zeros(1, 4)
        )
        torch.testing.assert_close(
            temporal_motion_scores(torch.ones(1, 2, 1, 2, 2)), torch.zeros(1, 1)
        )
        # Norm is over all channels/spatial positions, with invariance to
        # positive scaling up to epsilon, and no bf16 norm overflow.
        tiled = latent.expand(1, 2, 4, 2, 2).to(torch.bfloat16)
        torch.testing.assert_close(temporal_motion_scores(tiled * 10000), expected)
        with self.assertRaises(ValueError):
            temporal_motion_scores(torch.ones(1, 4))

    def test_motion_uses_clean_estimate_once_and_keeps_complete_frames(self):
        state = HSAState("motion", 42, 10, 2)
        clean = torch.ones(1, 1, 10, 2, 4)
        clean[:, :, 7:] = -1  # The largest difference is at frame 7.
        velocity = torch.full_like(clean, 100)
        velocity[:, :, 2:4] = -100  # Noisy sample has an unrelated large change.
        sample = clean + 0.75 * velocity
        self.assertNotEqual(
            temporal_motion_scores(sample)[0].argmax().item(), 7
        )
        for step in range(4):
            state.step = step
            state.observe(velocity, sample, 0.75)
            if step < 3:
                self.assertIsNone(state.baseline)
        # Frame 7 wins; zero-score ties deterministically choose frame 0.
        self.assertEqual(state.baseline_frames.tolist(), [0, 7])
        self.assertEqual(state.baseline.tolist(), [0, 1, 14, 15])
        torch.testing.assert_close(state.motion_scores, temporal_motion_scores(clean)[0])
        state.step = 8
        state.observe(torch.randn_like(velocity), torch.randn_like(sample), 0.5)
        self.assertEqual(state.baseline_frames.tolist(), [0, 7])

    def test_motion_ties_single_frame_and_nonfinite_scores(self):
        state = HSAState("motion", 42, 21, 1)
        state.step = 3
        zero = torch.zeros(1, 1, 21, 2, 2)
        state.observe(zero, zero, 0.5)
        self.assertEqual(state.baseline_frames.tolist(), [0, 1, 2, 3])
        state = HSAState("motion", 42, 1, 1)
        state.step = 3
        single = torch.ones(1, 1, 1, 2, 2)
        state.observe(single, single, 0.5)
        self.assertEqual(state.baseline_frames.tolist(), [0])
        state = HSAState("motion", 42, 10, 1)
        state.step = 3
        with self.assertRaisesRegex(ValueError, "current sample and sigma"):
            state.observe(torch.zeros(1, 1, 10, 2, 2))
        bad = torch.full((1, 1, 10, 2, 2), float("nan"))
        with self.assertRaisesRegex(RuntimeError, "Nonfinite temporal motion"):
            state.observe(bad, bad, 0.5)

    def test_random_frame_membership_does_not_depend_on_spatial_resolution(self):
        before = torch.random.get_rng_state().clone()
        small = HSAState("random", 42, 21, 2)
        large = HSAState("random", 42, 21, 6)
        torch.testing.assert_close(small.baseline_frames, large.baseline_frames)
        torch.testing.assert_close(before, torch.random.get_rng_state())

    def test_random_selects_complete_frames_and_rounding(self):
        state = HSAState("random", 42, 21, 6)
        self.assertEqual(state.baseline_frames.numel(), 4)
        expected = [f * 6 + p for f in state.baseline_frames.tolist() for p in range(6)]
        self.assertEqual(state.baseline.tolist(), expected)
        counts = []
        for step in range(40):
            state.step = step
            active = state.select_active("cpu")
            counts.append(126 if active is None else active.numel())
        self.assertEqual(counts.count(126), 16)
        self.assertAlmostEqual(sum(counts) / (40 * 126), 18 / 35)

    def test_dynamic_scores_whole_frame_relative_l1(self):
        state = HSAState("dynamic", 42, 10, 2)
        totals = torch.zeros(10)
        previous = None
        for step in range(4):
            tokens = torch.ones(1, 20, 4)
            # Frame 7 has one changing low-magnitude token and one large static
            # token. Ratio-of-sums must downweight it compared to frames 8 and 9.
            tokens[:, 14] = 1 + 10 * step
            tokens[:, 15] = 1000
            tokens[:, 16:18] = 1 + step
            tokens[:, 18:20] = 1 + 2 * step
            tokens[:, :2] = 0
            current = tokens.reshape(1, 10, -1)
            if previous is not None:
                totals += ((current - previous).abs().sum(-1) /
                           current.abs().sum(-1).clamp_min(1e-8))[0]
            previous = current
            state.step = step
            state.observe(unpatchify(tokens, (1, 1, 10, 2, 4)))
            if step < 3:
                self.assertIsNone(state.baseline)
        self.assertEqual(state.baseline_frames.tolist(), [8, 9])
        self.assertEqual(state.baseline.tolist(), [16, 17, 18, 19])
        self.assertEqual(totals.topk(2).indices.sort().values.tolist(), [8, 9])
        state.step = 5
        state.observe(torch.randn(1, 1, 10, 2, 4))
        self.assertEqual(state.baseline_frames.tolist(), [8, 9])

    @torch.no_grad()
    def test_multiframe_hooks_cache_cfg_and_full_refresh(self):
        model = TinyWan()
        state = HSAState("random", 42, 10, 6)
        latent = torch.randn(1, 1, 10, 4, 6)
        branch = False
        with state.hooks(model, lambda: branch):
            positive = patchify(model(latent)).clone()
            branch = True
            negative = patchify(model(latent + 5)).clone()
            branch = False
            state.step = 5
            output = patchify(model(latent + 1))
            skipped = torch.ones(60, dtype=torch.bool)
            skipped[state.baseline] = False
            self.assertEqual(state.observed_count, 12)
            torch.testing.assert_close(output[:, skipped], positive[:, skipped])
            torch.testing.assert_close(state.cache[(model.proj_out, True, "velocity")], negative)
            for block in model.blocks:
                freqs, rope = block.positions
                torch.testing.assert_close(freqs[0][:, 0], state.baseline.float() / 60)
                self.assertEqual(rope.shape[0], 12)
            state.step = 8
            refreshed = model(latent + 2)
            self.assertIsNone(state.active)
            self.assertEqual(state.observed_count, 60)
        torch.testing.assert_close(refreshed, model(latent + 2))

    def test_single_frame_and_invalid_configuration(self):
        state = HSAState("random", 42, 1, 6)
        self.assertEqual(state.baseline.tolist(), list(range(6)))
        for frames, spatial in [(0, 6), (1, 0), (-1, 6)]:
            with self.assertRaises(ValueError):
                HSAState("random", 42, frames, spatial)
        with self.assertRaises(ValueError):
            HSAState("dynamic", 42, 10, 6, num_steps=20)
        state = HSAState("dynamic", 42, 10, 6)
        with self.assertRaisesRegex(ValueError, "frame grid"):
            state.observe(torch.ones(1, 1, 9, 4, 6))
        with self.assertRaisesRegex(ValueError, "spatial token grid"):
            state.observe(torch.ones(1, 1, 10, 2, 2))


def install_wan_verification(num_steps=40):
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

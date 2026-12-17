"""CPU checks: python slurm/sem2/hsa/25layerwise_select/test_hsa.py."""

import copy
import io
import os
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import hsa
from hsa import HSAState, euler_step


class Attention(nn.Module):
    def forward(self, q, k, v):
        self.shapes = (q.shape[1], k.shape[1], v.shape[1])
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)


class Projection(nn.Linear):
    def forward(self, hidden):
        self.count = hidden.shape[1]
        return super().forward(hidden), None


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = Attention()
        self.ffn = nn.Linear(4, 4)

    def forward(self, hidden, context, temb, freqs, rope_cos_sin_cache=None):
        self.freqs = freqs
        self.rope = rope_cos_sin_cache
        q = (hidden * freqs[0] + freqs[1]).unsqueeze(2)
        return self.ffn(hidden + self.attn1(q, q, hidden.unsqueeze(2)).squeeze(2))


class TinyWan(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block(), Block()])
        self.proj_out = Projection(4, 4)

    def forward(self, hidden):
        n = hidden.shape[1]
        cos = torch.arange(n, dtype=hidden.dtype).unsqueeze(1) / n
        sin = 1 - cos
        for block in self.blocks:
            hidden = block(hidden, None, None, (cos, sin),
                           rope_cos_sin_cache=torch.cat((cos, sin), -1))
        return self.proj_out(hidden)[0]


class TestLayerwise(unittest.TestCase):
    def test_schedule_and_budget(self):
        state = HSAState("random", 1, 600)
        counts = []
        full = []
        for step in range(20):
            state.step = step
            if state.full_step():
                full.append(step)
            counts.append(600 if state.full_step() else state.keep_count)
        self.assertEqual(full, [0, 1, 4, 8, 12, 16, 18, 19])
        self.assertEqual(sum(counts) / (40 * 600), 0.25)

    def test_dynamic_ranks_current_layer_inputs_every_partial_step(self):
        state = HSAState("dynamic", 1, 12)
        first = torch.ones(1, 12, 4)
        for step in (0, 1):
            state.step = step
            for layer in (0, 1):
                for branch in (False, True):
                    self.assertIsNone(state.select_active(layer, branch, first))
        for step in (2, 3):
            state.step = step
            for layer in (0, 1):
                current = state.previous_inputs[(layer, False)].clone()
                indices = [2 * step + 2 * layer, 2 * step + 2 * layer + 1]
                current[:, indices] = 10
                selected = state.select_active(layer, False, current)
                self.assertEqual(selected.tolist(), indices)
                # The second CFG branch reuses membership despite different input.
                other = state.select_active(layer, True, first * 3)
                self.assertTrue(torch.equal(selected, other))

    def test_random_reselects_per_layer_step_and_is_seeded(self):
        hidden = torch.ones(1, 120, 4)
        states = [HSAState("random", 42, 120) for _ in range(2)]
        global_rng = torch.random.get_rng_state().clone()
        histories = []
        for state in states:
            choices = []
            for step in (2, 3, 5):
                state.step = step
                for layer in range(3):
                    active = state.select_active(layer, False, hidden)
                    self.assertEqual(active.unique().numel(), 20)
                    self.assertEqual(active.tolist(), sorted(active.tolist()))
                    self.assertTrue(torch.equal(active, state.select_active(layer, True, hidden)))
                    choices.append(active)
            histories.append(choices)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(*histories)))
        self.assertTrue(all(not torch.equal(a, b) for a, b in zip(histories[0], histories[0][1:])))
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))

    @torch.no_grad()
    def test_hooks_dense_equivalence_sparse_scatter_cfg_and_cleanup(self):
        for mode in ("random", "dynamic"):
            torch.manual_seed(8)
            model = TinyWan().eval()
            reference = copy.deepcopy(model)
            state = HSAState(mode, 32, 60)
            branch = False
            with state.hooks(model, lambda: branch):
                for step in range(6):
                    state.step = step
                    old = {key: value.clone() for key, value in state.cache.items()}
                    for branch in (False, True):
                        hidden = torch.randn(1, 60, 4) + 2 * int(branch)
                        output = model(hidden)
                        self.assertEqual(output.shape, hidden.shape)
                        self.assertTrue(torch.isfinite(output).all())
                        if state.full_step():
                            torch.testing.assert_close(output, reference(hidden))
                        else:
                            self.assertEqual(model.proj_out.count, 10)
                            cos = torch.arange(60).unsqueeze(1) / 60
                            for block in model.blocks:
                                active = state.selections[block]
                                inactive = torch.ones(60, dtype=torch.bool)
                                inactive[active] = False
                                self.assertEqual(block.attn1.shapes, (10, 60, 60))
                                torch.testing.assert_close(block.freqs[0], cos[active])
                                torch.testing.assert_close(block.rope[:, :1], cos[active])
                                for obj, label in ((block, "hidden"), (block.attn1, "k"), (block.attn1, "v")):
                                    key = (obj, branch, label)
                                    torch.testing.assert_close(state.cache[key][:, inactive], old[key][:, inactive])
                            last = state.selections[model.blocks[-1]]
                            inactive = torch.ones(60, dtype=torch.bool)
                            inactive[last] = False
                            key = (model.proj_out, branch, "velocity")
                            torch.testing.assert_close(output[:, inactive], old[key][:, inactive])
                    # Updating negative CFG caches must leave positive caches alone.
                    positive = {k: v.clone() for k, v in state.cache.items() if k[1] is False}
                    model(torch.randn(1, 60, 4))
                    for key, value in positive.items():
                        torch.testing.assert_close(state.cache[key], value)
            self.assertFalse(state.cache)
            self.assertFalse(state.previous_inputs)
            for module in model.modules():
                self.assertFalse(module._forward_hooks)
                self.assertFalse(module._forward_pre_hooks)

    def test_exception_removes_hooks(self):
        model = TinyWan()
        state = HSAState("random", 1, 60)
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with state.hooks(model, lambda: False):
                raise RuntimeError("test failure")
        for module in model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

    def test_euler_uses_original_sigmas(self):
        class Scheduler:
            step_index = 1
            _step_index = 1
            sigmas = torch.tensor([1., 0.8, 0.3, 0.])
        scheduler = Scheduler()
        result, = euler_step(scheduler, torch.tensor([2.]), None, torch.tensor([4.]))
        torch.testing.assert_close(result, torch.tensor([3.]))
        self.assertEqual(scheduler._step_index, 2)

    def test_invalid_configuration(self):
        for args in (("step-random", 1, 10), ("random", 1, 0), ("random", 1, 10, 40)):
            with self.assertRaises(ValueError):
                HSAState(*args)

    @torch.no_grad()
    def test_installed_denoising_lifecycle(self):
        class Scheduler:
            def __init__(self):
                self.sigmas = torch.linspace(1, 0, 21)
                self._step_index = None

            @property
            def step_index(self):
                return self._step_index

            def _init_step_index(self, timestep):
                self._step_index = int(timestep)

        class Stage:
            def _denoise(self, batch, args):
                hidden = torch.ones(1, 60, 4)
                for step in range(20):
                    batch.is_cfg_negative = False
                    positive = self.transformer(hidden)
                    batch.is_cfg_negative = True
                    negative = self.transformer(hidden + 1)
                    hidden, = batch.scheduler.step(negative + 6 * (positive - negative), step, hidden)
                return hidden

        module = ModuleType("sglang.multimodal_gen.runtime.pipelines_core.stages.denoising")
        module.DenoisingStage = Stage
        original = Stage._denoise
        for mode, warmup in (("random", False), ("dynamic", False), ("off", False), ("dynamic", True)):
            Stage._denoise = original
            stage = Stage()
            stage.transformer = TinyWan()
            batch = SimpleNamespace(scheduler=Scheduler(), seed=[42],
                                    latents=torch.zeros(1, 1, 1, 2, 120),
                                    is_warmup=warmup, is_cfg_negative=False)
            with patch.dict(sys.modules, {module.__name__: module}), patch.object(hsa, "validate"), redirect_stdout(io.StringIO()) as log:
                hsa.install_hsa(mode)
                output = stage._denoise(batch, SimpleNamespace())
            self.assertTrue(torch.isfinite(output).all())
            self.assertNotIn("step", batch.scheduler.__dict__)
            for block in stage.transformer.blocks:
                self.assertFalse(block._forward_hooks)
                self.assertFalse(block._forward_pre_hooks)
            if warmup:
                self.assertEqual(log.getvalue(), "")
            else:
                fraction = "0.500000" if mode == "off" else "0.250000"
                self.assertIn("fraction of 40-step reference=" + fraction, log.getvalue())

    def test_spawned_worker_installs_layerwise_preset(self):
        class Stage:
            def _denoise(self, *args):
                raise AssertionError("not executed")

        module = ModuleType("sglang.multimodal_gen.runtime.pipelines_core.stages.denoising")
        module.DenoisingStage = Stage
        for mode in ("dynamic", "random", "off"):
            original = lambda *args: None
            Stage._denoise = original
            with patch.dict(sys.modules, {module.__name__: module}), patch.dict(os.environ, {"HSA_MODE": mode}):
                runpy.run_path(str(Path(__file__).with_name("hsa.py")), run_name="__mp_main__")
            self.assertIsNot(Stage._denoise, original)
            self.assertEqual(Stage._denoise._hsa_steps, 20)


if __name__ == "__main__":
    unittest.main()

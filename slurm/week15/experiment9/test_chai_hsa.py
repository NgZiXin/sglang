"""CPU tests against the repository's real UniPC and Wan block forward code."""

import ast
import copy
import importlib.util
import inspect
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import chai_hsa_runtime as runtime
from chai_hsa_runtime import (
    ChaiHSAExperiment, FULL_STEPS, INJECT_STEPS, MASK_STEPS, MultirateUniPC,
    eating_attention_scores, eating_token_positions, latent_mask, predict_coarse_endpoint,
    normalized_spatial_attention,
    schedule_subset, select_eating_mask,
)
from wan_chai_hsa import experiment_plan, parse_args


torch.set_num_threads(1)


def repo_root():
    configured = os.environ.get('CHAI_HSA_REPO_ROOT')
    if configured:
        return Path(configured)
    for parent in Path(__file__).resolve().parents:
        if (parent / 'python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py').is_file():
            return parent
    raise RuntimeError('Set CHAI_HSA_REPO_ROOT to the SGLang checkout')


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope='module')
def scheduler_class():
    root = repo_root() / 'python/sglang/multimodal_gen/runtime/models/schedulers'
    name = 'sglang.multimodal_gen.runtime.models.schedulers.base'
    original = sys.modules.get(name)
    load_file(name, root / 'base.py')
    module = load_file('_chai_hsa_reference_unipc', root / 'scheduling_flow_unipc_multistep.py')
    yield module.FlowUniPCMultistepScheduler
    if original is None:
        sys.modules.pop(name, None)
    else:
        sys.modules[name] = original


def new_scheduler(cls):
    scheduler = cls(shift=8.0, timestep_schedule=0)
    scheduler.set_timesteps(50, device='cpu')
    return scheduler


def field(x, step):
    return 0.05 * x.sin() + 0.01 * (step + 1)


def test_schedule_and_cli():
    plan = experiment_plan(parse_args(['--output-dir', 'unused']))
    assert plan['prompt_a'] == 'a person holding a burger'
    assert plan['prompt_b'] == 'a person eating a burger'
    assert plan['mask_entity'] == 'eating'
    assert plan['inactive_latents'] == 'held_at_full_anchor_then_UniP_jump_before_next_full_evaluation'
    assert len(FULL_STEPS) == 39
    assert plan['partial_steps'] == [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15]
    assert plan['injection_steps'] == list(range(2, 17))
    assert plan['mask_refresh_steps'] == [2, 6, 11]
    assert plan['mask_policy'] == 'per_frame_cumulative_attention_mass'
    assert plan['mask_normalization'] == 'spatial_patches_within_each_latent_frame'
    assert plan['eating_attention_mass_fractions'] == [0.90, 0.90, 0.90]
    assert [phase['attention_mass'] for phase in plan['mask_phases']] == [0.90, 0.90, 0.90]
    uniform = experiment_plan(parse_args(['--output-dir', 'unused', '--eating-fraction', '0.4']))
    assert uniform['eating_attention_mass_fractions'] == [0.4, 0.4, 0.4]
    assert all(s in FULL_STEPS for s in MASK_STEPS)
    with pytest.raises(SystemExit):
        parse_args(['--output-dir', 'unused', '--steps-b', '10'])


def test_subset_does_not_shift_sigmas_again(scheduler_class):
    template = new_scheduler(scheduler_class)
    coarse = schedule_subset(template, FULL_STEPS)
    torch.testing.assert_close(coarse.sigmas[:-1], template.sigmas[list(FULL_STEPS)], rtol=0, atol=0)
    assert coarse.sigmas[-1] == 0
    assert len(coarse.timesteps) == 39


def test_coarse_endpoint_prediction_is_read_only_and_matches_unipc(scheduler_class):
    template = new_scheduler(scheduler_class)
    coarse = schedule_subset(template, FULL_STEPS)
    sample = torch.tensor([[[[[0.4, -0.2]]]]])
    for step in (0, 1):
        output = coarse.step(field(sample, step), template.timesteps[step], sample, return_dict=False)[0]
        sample = output
    # The committed step-2 anchor differs from the step-6 endpoint prediction.
    anchor = coarse.last_sample.clone()
    sigmas = coarse.sigmas.clone()
    histories = [None if p is None else p.clone() for p in coarse.model_outputs]
    times = list(coarse.timestep_list)
    index = coarse.step_index
    p6 = predict_coarse_endpoint(coarse, anchor)
    p6_again = predict_coarse_endpoint(coarse, anchor)
    torch.testing.assert_close(p6, p6_again, rtol=0, atol=0)
    torch.testing.assert_close(p6, output, rtol=0, atol=0)
    torch.testing.assert_close(coarse.sigmas, sigmas, rtol=0, atol=0)
    assert coarse.step_index == index and coarse.timestep_list == times
    for actual, before in zip(coarse.model_outputs, histories):
        if before is not None:
            torch.testing.assert_close(actual, before, rtol=0, atol=0)


def test_all_active_matches_unmodified_dense_unipc(scheduler_class):
    template = new_scheduler(scheduler_class)
    dense = schedule_subset(template, list(range(50)))
    regional = MultirateUniPC(template)
    actual = expected = torch.tensor([[[[[0.4, -0.2, 0.8]]]]])
    mask = torch.ones_like(actual, dtype=torch.bool)
    for step in range(50):
        expected = dense.step(field(expected, step), template.timesteps[step], expected, return_dict=False)[0]
        actual = regional.advance(step, actual, field(actual, step), mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert regional.coarse.step_index == len(FULL_STEPS)


def test_all_inactive_matches_real_coarse_unipc(scheduler_class):
    template = new_scheduler(scheduler_class)
    reference = schedule_subset(template, FULL_STEPS)
    regional = MultirateUniPC(template)
    actual = torch.tensor([[[[[0.4, -0.2, 0.8]]]]])
    mask = torch.zeros_like(actual, dtype=torch.bool)
    for step in range(50):
        if step in FULL_STEPS:
            prediction = field(actual, step)
            endpoint = reference.step(prediction, template.timesteps[step], actual, return_dict=False)[0]
            anchor = reference.last_sample.clone()
        else:
            prediction = torch.full_like(actual, 10000)  # Must have no influence.
        actual = regional.advance(step, actual, prediction, mask)
        endpoint_due = step + 1 in FULL_STEPS or step + 1 == 50
        expected = endpoint if endpoint_due else anchor
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if endpoint_due:
            torch.testing.assert_close(actual, endpoint, rtol=0, atol=0)


def test_mask_switches_restart_invalid_fine_histories(scheduler_class):
    def run(poison):
        solver = MultirateUniPC(new_scheduler(scheduler_class))
        x = torch.tensor([[[[[0.4, -0.2, 0.8, 0.5]]]]])
        for step in range(50):
            if step == 0 or step >= 15:
                mask = torch.ones_like(x, dtype=torch.bool)
            elif step < 5:
                mask = torch.tensor([[[[[True, False, False, False]]]]])
            elif step < 10:
                mask = torch.tensor([[[[[False, True, False, False]]]]])
            else:
                mask = torch.tensor([[[[[False, True, True, False]]]]])
            prediction = field(x, step)
            if poison and step not in FULL_STEPS:
                prediction = torch.where(mask, prediction, torch.full_like(prediction, 10000))
            x = solver.advance(step, x, prediction, mask)
            assert torch.isfinite(x).all()
        return x, solver
    clean, solver = run(False)
    poisoned, _ = run(True)
    torch.testing.assert_close(clean, poisoned, rtol=0, atol=0)
    assert [e['step'] for e in solver.events if e['fine_history_restarted']] == [6, 11, 16]
    assert [e['step'] for e in solver.events if e['full']] == [s + 1 for s in FULL_STEPS]


def test_mid_interval_mask_change_is_rejected(scheduler_class):
    solver = MultirateUniPC(new_scheduler(scheduler_class))
    x = torch.ones(1, 1, 1, 1, 2)
    mask = torch.tensor([[[[[True, False]]]]])
    for step in (0, 1):
        x = solver.advance(step, x, field(x, step), mask)
    with pytest.raises(RuntimeError, match='frozen'):
        solver.advance(2, x, field(x, 2), ~mask)


def test_attention_scores_use_all_text_keys_and_support_split_words():
    torch.manual_seed(4)
    q = torch.randn(1, 11, 4, 6)
    k = torch.randn(1, 7, 4, 6)
    expected = ((q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)) / 6**0.5)
    expected = expected.softmax(-1)[..., [2, 3]].sum(-1).mean(1).squeeze(0)
    actual = eating_attention_scores(q, k, [2, 3], chunk_size=3, head_stride=1)
    torch.testing.assert_close(actual, expected)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        under_autocast = eating_attention_scores(q, k, [2, 3], chunk_size=3, head_stride=1)
    torch.testing.assert_close(under_autocast, expected)
    assert not torch.all(actual == 1)  # Softmax over only the eating keys would fail.


def test_mask_covers_each_frame_and_patch_mapping():
    scores = torch.arange(32).float()
    mask = select_eating_mask(scores, (2, 4, 4), 0.25, 0, 0)
    assert mask.reshape(2, -1).sum(1).tolist() == [3, 4]
    expanded = select_eating_mask(scores, (2, 4, 4), 0.25, 1, 1)
    assert bool((expanded | mask).eq(expanded).all())
    pixels = latent_mask(mask, (2, 4, 4), (1, 2, 2))
    assert pixels.shape == (1, 1, 2, 8, 8)
    assert pixels.sum() == mask.sum() * 4


def test_attention_mass_selects_variable_counts_independently_per_frame():
    scores = torch.tensor([[[8., 1., .5, .5]], [[1., 1., 1., 1.]]])
    grid = (2, 1, 4)
    normalized = normalized_spatial_attention(scores.reshape(-1), grid)
    torch.testing.assert_close(normalized.sum((1, 2)), torch.ones(2, dtype=torch.float64))
    torch.testing.assert_close(normalized[0, 0], torch.tensor([.8, .1, .05, .05], dtype=torch.float64))
    mask = select_eating_mask(scores.reshape(-1), grid, .75).reshape(grid)
    assert mask.tolist() == [[[True, False, False, False]], [[True, True, True, False]]]
    # Changing a frame's overall attention strength must not change its mask
    # or make it compete against another frame's spatial patches.
    scaled = scores * torch.tensor([1000., .0001]).reshape(2, 1, 1)
    assert torch.equal(select_eating_mask(scaled.reshape(-1), grid, .75).reshape(grid), mask)


@pytest.mark.parametrize('fraction,count', [(.65, 2), (.7, 2), (.75, 3)])
def test_attention_mass_includes_the_threshold_crossing_patch(fraction, count):
    scores = torch.tensor([4., 3., 2., 1.])
    mask = select_eating_mask(scores, (1, 1, 4), fraction)
    assert mask.tolist() == [i < count for i in range(4)]
    assert scores[mask].sum() >= scores.sum() * fraction
    assert scores[:count - 1].sum() < scores.sum() * fraction


def test_zero_attention_frame_uses_uniform_fallback():
    scores = torch.zeros(4)
    normalized = normalized_spatial_attention(scores, (1, 1, 4))
    torch.testing.assert_close(normalized, torch.full((1, 1, 4), .25, dtype=torch.float64))
    assert select_eating_mask(scores, (1, 1, 4), .5).tolist() == [True, True, False, False]


def test_full_attention_mass_retains_positive_support_only():
    scores = torch.tensor([0., 2., 3., 0.])
    assert select_eating_mask(scores, (1, 1, 4), 1).tolist() == [False, True, True, False]


@pytest.mark.parametrize('bad_score', [-1., float('nan'), float('inf')])
def test_attention_mass_rejects_invalid_weights(bad_score):
    with pytest.raises(ValueError, match='Invalid cross-attention'):
        select_eating_mask(torch.tensor([1., bad_score]), (1, 1, 2), .75)


def test_zero_attention_fallback_and_normalized_maps_are_audited(tmp_path):
    import numpy as np
    experiment = ChaiHSAExperiment(tmp_path, [3], [0], eating_fraction=.75)
    experiment.begin_run('hybrid')
    experiment.begin_step(1, torch.zeros(1, 1, 2, 4, 4), (1, 2, 2))
    experiment.score_sum, experiment.score_count = torch.zeros(8), 1
    experiment.finish_mask(torch.device('cpu'))
    event = experiment.mask_events[0]
    assert event['zero_attention_frames'] == [0, 1]
    assert event['selected_tokens_per_frame'] == [3, 3]
    assert event['retained_attention_mass_per_frame'] == [.75, .75]
    with np.load(tmp_path / 'masks' / 'step_02.npz') as data:
        assert data['normalized_spatial_attention'].shape == (2, 2, 2)
        assert np.all(data['normalized_spatial_attention'] == .25)


def test_token_positions_include_special_tokens_and_multiple_subtokens():
    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {'input_ids': [91, 92] if text == 'eating' else [0, 7, 8, 91, 92, 1]}
        def convert_ids_to_tokens(self, ids):
            return list(map(str, ids))
    assert eating_token_positions(Tokenizer(), 'a person eating a burger')[0] == [3, 4]


class TupleLinear(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class ModulatedNorm(nn.Module):
    def forward(self, x, shift, scale):
        return F.layer_norm(x, (x.shape[-1],)) * (1 + scale) + shift


class ResidualNorm(nn.Module):
    def forward(self, x, update, gate, shift, scale):
        result = x + update * gate
        return F.layer_norm(result, (result.shape[-1],)) * (1 + scale) + shift, result


class Attention(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        ).transpose(1, 2)


def rotate(x, cos, sin, is_neox_style=False):
    # Same adjacent-pair layout as Wan, on CPU and preserving original positions.
    cos, sin = cos[None, :, None], sin[None, :, None]
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2)


def wan_forward(class_name, extra_globals=None):
    path = repo_root() / 'python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    function = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward'))
    function.decorator_list = []
    scope = dict(torch=torch, _is_cuda=False, USE_AITER=False, _apply_rotary_emb=rotate)
    scope.update(extra_globals or {})
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), scope)
    return scope['forward']


class TinyCross(nn.Module):
    def __init__(self, forward):
        super().__init__()
        self.to_q = TupleLinear(8, 8)
        self.to_k = TupleLinear(8, 8)
        self.to_v = TupleLinear(8, 8)
        self.to_out = TupleLinear(8, 8)
        self.norm_q = self.norm_k = nn.Identity()
        self.tp_rmsnorm = False
        self.local_num_heads, self.head_dim = 2, 4
        self.attn = Attention()
        self.forward = forward.__get__(self)


class TinyBlock(nn.Module):
    def __init__(self, block_forward, cross_forward):
        super().__init__()
        self.scale_shift_table = nn.Parameter(torch.ones(1, 6, 8) * 0.1)
        self.norm1 = ModulatedNorm()
        self.to_q, self.to_k, self.to_v = (TupleLinear(8, 8) for _ in range(3))
        self.to_out = TupleLinear(8, 8)
        self.norm_q = self.norm_k = nn.Identity()
        self.tp_rmsnorm = False
        self.local_num_heads, self.dim_head = 2, 4
        self.chai_kv_block_index = None
        self.attn1 = Attention()
        self.attn2 = TinyCross(cross_forward)
        self.self_attn_residual_norm = ResidualNorm()
        self.cross_attn_residual_norm = ResidualNorm()
        self.ffn = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
        self.mlp_residual = lambda update, gate, residual: residual + gate * update
        self.forward = block_forward.__get__(self)


class TinyModel(nn.Module):
    patch_size = (1, 2, 2)

    def __init__(self):
        super().__init__()
        bf, cf = wan_forward('WanTransformerBlock'), wan_forward('WanT2VCrossAttention')
        self.blocks = nn.ModuleList([TinyBlock(bf, cf) for _ in range(3)])
        self.embed = nn.Linear(4, 8)
        self.head = nn.Linear(8, 4)

    def forward(self, x, text, step):
        hidden = x.reshape(1, 1, 2, 2, 2, 2, 2).permute(0, 2, 3, 5, 1, 4, 6).reshape(1, 8, 4)
        hidden = self.embed(hidden)
        angle = torch.arange(8).float()[:, None] * torch.tensor([[0.2, 0.4]])
        freqs = (angle.cos(), angle.sin())
        temb = torch.full((1, 6, 8), 0.01 * (step + 1))
        for block in self.blocks:
            hidden = block(hidden, text, temb, freqs, None)
        output = self.head(hidden).reshape(1, 2, 2, 2, 1, 2, 2)
        return output.permute(0, 4, 1, 2, 5, 3, 6).reshape(1, 1, 2, 4, 4)


class TinyRotary:
    def forward_from_grid(self, grid, **kwargs):
        angle = torch.arange(grid[0] * grid[1] * grid[2]).float()[:, None] * torch.tensor([[0.2, 0.4]])
        return angle.cos(), angle.sin()


class TinyCondition(nn.Module):
    def forward(self, timestep, text, image, timestep_seq_len=None):
        temb = timestep.float().reshape(-1, 1).expand(-1, 8) * 0.01
        return temb, temb.repeat(1, 6), text, image


def reference_packed_rotary():
    path = repo_root() / 'python/sglang/multimodal_gen/runtime/layers/rotary_embedding/utils.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    function = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                                  and n.name == 'apply_flashinfer_rope_qk_inplace'))
    function.decorator_list = []
    scope = dict(torch=torch, Optional=Optional, Tuple=Tuple,
                 flashinfer_apply_rope_inplace=None,
                 current_platform=SimpleNamespace(is_npu=lambda: False),
                 _warn_about_missing_flashinfer=lambda: None)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), scope)
    return scope[function.name]


class ActualWanTinyModel(TinyModel):
    """Run Wan's actual model forward, including its real block call convention.

    The CUDA-style packed RoPE path runs the repository's actual CPU fallback,
    so its cache indexing is exercised without CUDA kernels or model weights.
    """
    def __init__(self, context):
        super().__init__()
        packed_rotary = reference_packed_rotary()
        for block in self.blocks:
            block.forward.__func__.__globals__.update(
                _is_cuda=True, apply_flashinfer_rope_qk_inplace=packed_rotary,
            )
        self.sp_size, self.cnt = 1, 0
        self.patch_embedding = nn.Conv3d(1, 8, kernel_size=self.patch_size, stride=self.patch_size)
        self.rotary_emb = TinyRotary()
        self.condition_embedder = TinyCondition()
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 2, 8))
        self.norm_out = ModulatedNorm()
        self.proj_out = TupleLinear(8, 4)
        self.actual_forward = wan_forward('WanTransformer3DModel', dict(
            get_forward_context=lambda: context,
            current_platform=SimpleNamespace(is_amp_supported=lambda: False),
            _is_cuda=True,
        )).__get__(self)

    def begin_spectrum_step(self):
        return True

    def should_skip_forward_for_cached_states(self, **kwargs):
        return False

    def forward(self, x, text, step):
        return self.actual_forward(
            hidden_states=x, encoder_hidden_states=text,
            timestep=torch.tensor([step]), guidance=torch.tensor([6.0]),
        )


class TinyStage:
    def __init__(self, model, context):
        self.transformer = model
        self.context = context
        torch.manual_seed(22)
        self.positive = torch.randn(1, 5, 8)
        self.negative = torch.randn(1, 5, 8)

    def expand_timestep_before_forward(self, *args):
        return args[2]

    def _predict_noise_with_cfg(self, **kwargs):
        step, batch = kwargs['timestep_index'], kwargs['batch']
        self.last_guidance = kwargs.get('guidance')
        outputs = []
        for negative, text in ((False, self.positive), (True, self.negative)):
            batch.is_cfg_negative = negative
            self.context.current_timestep, self.context.forward_batch = step, batch
            outputs.append(self.transformer(kwargs['latent_model_input'], text, step))
        return outputs[1] + 2 * (outputs[0] - outputs[1])

    def _run_denoising_step(self, ctx, step, batch, server):
        prediction = self._predict_noise_with_cfg(
            timestep_index=step.step_index, batch=batch, latent_model_input=ctx.latents,
        )
        ctx.latents = ctx.scheduler.step(prediction, step.t_device, ctx.latents, return_dict=False)[0]

    def post_forward_for_ti2v_task(self, batch, server, reserved, latents, z):
        return latents


@torch.inference_mode()
def tiny_run(experiment, stage, scheduler, mode, guidance=None):
    experiment.begin_run(mode)
    stage.latent_trace = []
    torch.manual_seed(1)
    ctx = SimpleNamespace(
        latents=torch.randn(1, 1, 2, 4, 4), scheduler=scheduler,
        target_dtype=torch.float32, seq_len=8, reserved_frames_mask=None,
        guidance=guidance, extra={}, cfg_policy=None, z=None, timesteps=scheduler.timesteps,
    )
    batch = SimpleNamespace(is_warmup=False, is_cfg_negative=False, image_latent=None,
                            enable_sequence_shard=False, enable_teacache=False, enable_spectrum=False)
    for s in range(50):
        step = SimpleNamespace(step_index=s, t_device=scheduler.timesteps[s],
                               current_model=stage.transformer, attn_metadata=None,
                               current_guidance_scale=2)
        stage._run_denoising_step(ctx, step, batch, None)
        assert torch.isfinite(ctx.latents).all()
        if experiment.solver is not None:
            stage.latent_trace.append((ctx.latents.clone(), experiment.solver.mask.clone()))
    return ctx.latents.clone(), experiment.audit(len(stage.transformer.blocks))


@pytest.mark.parametrize('guidance', [None, torch.tensor([6.0])], ids=['no_guidance', 'wan_default_guidance'])
@pytest.mark.parametrize('actual_model_forward', [False, True], ids=['positional_blocks', 'actual_wan_model_forward'])
def test_actual_wan_forward_hooks_match_dense_when_mask_is_full(tmp_path, scheduler_class, guidance, actual_model_forward):
    torch.manual_seed(3)
    context = SimpleNamespace()
    model = ActualWanTinyModel(context) if actual_model_forward else TinyModel()
    stage = TinyStage(model, context)
    original = stage._run_denoising_step
    experiment = ChaiHSAExperiment(tmp_path, [3], [0, 1, 2], eating_fraction=1,
                                   spatial_radius=0, temporal_radius=0,
                                   context_getter=lambda: context)
    experiment.install(stage)
    try:
        _, source = tiny_run(experiment, stage, new_scheduler(scheduler_class), 'source')
        hybrid, report = tiny_run(experiment, stage, new_scheduler(scheduler_class), 'hybrid', guidance)
        assert stage.last_guidance is guidance
        dense, control = tiny_run(experiment, stage, new_scheduler(scheduler_class), 'dense')
        torch.testing.assert_close(hybrid, dense, rtol=2e-6, atol=2e-6)
        assert source['counts']['source_captures'] == 30
        assert report['counts']['source_injections'] == control['counts']['source_injections'] == 30
    finally:
        experiment.close()
    assert stage._run_denoising_step == original


@pytest.mark.parametrize('actual_model_forward', [False, True], ids=['positional_blocks', 'actual_wan_model_forward'])
def test_actual_wan_forward_skips_inactive_tokens_and_uses_last_full_kv(tmp_path, scheduler_class, actual_model_forward):
    torch.manual_seed(3)
    context = SimpleNamespace()
    model = ActualWanTinyModel(context) if actual_model_forward else TinyModel()
    stage = TinyStage(model, context)
    experiment = ChaiHSAExperiment(tmp_path, [3], [0, 1, 2], eating_fraction=0.25,
                                   spatial_radius=0, temporal_radius=0,
                                   context_getter=lambda: context)
    experiment.install(stage)
    try:
        tiny_run(experiment, stage, new_scheduler(scheduler_class), 'source')
        _, report = tiny_run(experiment, stage, new_scheduler(scheduler_class), 'hybrid')
        assert report['transformer_token_compute_fraction'] == (39 + 11 * 0.25) / 50
        events = [e for e in report['attention'] if e['context'] == 'fresh_eating_and_cached_target']
        assert len(events) == 11 * 2 * 2  # Partial steps, CFG branches, deeper layers.
        for event in events:
            assert event['queries'] == 2 and event['context_tokens'] == 8
            assert event['cache_step'] == (2 if event['step'] <= 5 else 6 if event['step'] <= 10 else 11)
        assert len(list((tmp_path / 'masks').glob('*.npz'))) == 3
        assert [e['active_tokens'] for e in report['masks']] == [2, 2, 2]
    finally:
        experiment.close()


def test_inactive_kv_is_unchanged_while_active_entries_refresh(tmp_path):
    context = SimpleNamespace(forward_batch=SimpleNamespace(is_cfg_negative=False))
    experiment = ChaiHSAExperiment(tmp_path, [0], [1], context_getter=lambda: context)
    experiment.begin_run('hybrid')
    experiment.step, experiment.partial, experiment.num_tokens = 1, False, 4
    q, k, v = (torch.randn(1, 4, 2, 4) for _ in range(3))
    hook = experiment.self_attention_hook(1)
    hook(None, (q, k, v))
    old_k, old_v = k.clone(), v.clone()
    experiment.step, experiment.partial = 2, True
    experiment.active_indices = torch.tensor([1, 3])
    fresh_k, fresh_v = torch.ones(1, 2, 2, 4), torch.ones(1, 2, 2, 4) * 2
    _, actual_k, actual_v = hook(None, (q[:, :2], fresh_k, fresh_v))
    torch.testing.assert_close(actual_k[:, [0, 2]], old_k[:, [0, 2]], rtol=0, atol=0)
    torch.testing.assert_close(actual_v[:, [0, 2]], old_v[:, [0, 2]], rtol=0, atol=0)
    torch.testing.assert_close(actual_k[:, [1, 3]], fresh_k, rtol=0, atol=0)
    torch.testing.assert_close(actual_v[:, [1, 3]], fresh_v, rtol=0, atol=0)
    # A negative branch cannot silently consume the positive cache.
    context.forward_batch.is_cfg_negative = True
    with pytest.raises(RuntimeError, match='no target full-step'):
        hook(None, (q[:, :2], fresh_k, fresh_v))


@pytest.mark.parametrize('call_style', ['positional', 'keyword_rope', 'all_keywords', 'default_rope'])
def test_partial_hook_argument_binding_and_original_rope_positions(tmp_path, call_style):
    context = SimpleNamespace(current_timestep=2, forward_batch=SimpleNamespace(
        is_cfg_negative=False, is_warmup=False,
    ))
    experiment = ChaiHSAExperiment(tmp_path, [0], [0], context_getter=lambda: context)
    experiment.begin_run('hybrid')
    experiment.token_mask = torch.tensor([False, True, False, False, True, False, True, False])
    experiment.begin_step(2, torch.zeros(1, 1, 2, 4, 4), (1, 2, 2))
    block = TinyModel().blocks[0]
    hidden, text, temb = torch.randn(1, 8, 8), torch.randn(1, 5, 8), torch.randn(1, 6, 8)
    freqs = (torch.arange(16).reshape(8, 2).float(), torch.arange(16, 32).reshape(8, 2).float())
    cache = torch.cat(freqs, dim=-1)
    args = (hidden, text, temb, freqs)
    kwargs = {}
    if call_style == 'positional':
        args += (cache,)
    elif call_style == 'keyword_rope':
        kwargs['rope_cos_sin_cache'] = cache
    elif call_style == 'all_keywords':
        kwargs = dict(hidden_states=hidden, encoder_hidden_states=text, temb=temb,
                      freqs_cis=freqs, rope_cos_sin_cache=cache)
        args = ()
    output_args, output_kwargs = experiment.block_pre_hook(0)(block, args, kwargs)
    bound = inspect.signature(block.forward).bind(*output_args, **output_kwargs).arguments
    selected = torch.tensor([1, 4, 6])
    torch.testing.assert_close(bound['hidden_states'], hidden[:, selected])
    for actual, original in zip(bound['freqs_cis'], freqs):
        torch.testing.assert_close(actual, original[selected])
    assert bound['encoder_hidden_states'] is text and bound['temb'] is temb
    if call_style == 'default_rope':
        assert bound['rope_cos_sin_cache'] is None
    else:
        torch.testing.assert_close(bound['rope_cos_sin_cache'], cache[selected])


def test_phase_attention_mass_controls_variable_sparse_query_counts(tmp_path, scheduler_class):
    torch.manual_seed(3)
    context = SimpleNamespace()
    stage = TinyStage(ActualWanTinyModel(context), context)
    experiment = ChaiHSAExperiment(tmp_path, [3], [0, 1, 2], context_getter=lambda: context)
    experiment.install(stage)
    try:
        tiny_run(experiment, stage, new_scheduler(scheduler_class), 'source')
        _, report = tiny_run(experiment, stage, new_scheduler(scheduler_class), 'hybrid', torch.tensor([6.0]))
        counts = [event['active_tokens'] for event in report['masks']]
        assert [event['requested_attention_mass'] for event in report['masks']] == [0.90, 0.90, 0.90]
        assert report['transformer_token_compute_fraction'] == (39 + 3 * counts[0] / 8 + 4 * counts[1] / 8 + 4 * counts[2] / 8) / 50
        for event in report['masks']:
            assert sum(event['selected_tokens_per_frame']) == event['active_tokens']
            assert len(event['retained_attention_mass_per_frame']) == 2
            assert min(event['retained_attention_mass_per_frame']) >= event['requested_attention_mass'] - 1e-12
            import numpy as np
            with np.load(tmp_path / 'masks' / f'step_{event["step"]:02d}.npz') as data:
                scores = torch.from_numpy(data['scores'].copy()).double().reshape(2, -1)
                mask = torch.from_numpy(data['mask'].copy()).reshape(2, -1)
                mass = (scores * mask).sum(1) / scores.sum(1)
                torch.testing.assert_close(mass, torch.tensor(event['retained_attention_mass_per_frame']), rtol=1e-6, atol=1e-6, check_dtype=False)
                smallest = scores.masked_fill(~mask, float('inf')).min(1).values
                without_last = ((scores * mask).sum(1) - smallest) / scores.sum(1)
                assert bool((without_last < event['requested_attention_mass'] + 1e-12).all())
        for event in report['attention']:
            if event['context'] == 'fresh_eating_and_cached_target':
                expected = counts[0] if event['step'] <= 5 else counts[1] if event['step'] <= 10 else counts[2]
                assert event['queries'] == expected
                assert event['context_tokens'] == 8
    finally:
        experiment.close()


def test_inactive_latents_hold_and_only_advance_before_full_evaluations(tmp_path, scheduler_class):
    torch.manual_seed(3)
    context = SimpleNamespace()
    stage = TinyStage(ActualWanTinyModel(context), context)
    experiment = ChaiHSAExperiment(tmp_path, [3], [0, 1, 2], context_getter=lambda: context,
                                   eating_fractions=(.75, .50, .25))
    experiment.install(stage)
    try:
        tiny_run(experiment, stage, new_scheduler(scheduler_class), 'source')
        tiny_run(experiment, stage, new_scheduler(scheduler_class), 'hybrid', torch.tensor([6.0]))
        events = experiment.solver.events
        assert [e['step'] for e in events if e['coarse_predictor_called']] == [5, 10, 15]
        # Index 1 is the assembled input for step 3; indices 2 and 3 assemble
        # steps 4 and 5. All keep the same inactive coordinates from full step 2.
        for start, stop in ((1, 4), (5, 9), (10, 14)):
            anchor_state, anchor_mask = stage.latent_trace[start]
            inactive = ~anchor_mask.expand_as(anchor_state)
            for index in range(start, stop):
                state, mask = stage.latent_trace[index]
                assert torch.equal(mask, anchor_mask)
                torch.testing.assert_close(state[inactive], anchor_state[inactive], rtol=0, atol=0)
                assert events[index]['inactive_update'] == 'held_at_full_anchor'
            assert events[stop]['inactive_update'] == 'advanced_to_coarse_endpoint'
    finally:
        experiment.close()


def test_deferred_updates_preserve_active_and_full_step_results(tmp_path, scheduler_class, monkeypatch):
    class EagerReferenceMultirate(MultirateUniPC):
        """Reconstruct experiment 4's intermediate UniP predictions for comparison."""
        def advance(self, step, sample, prediction, next_mask):
            result = super().advance(step, sample, prediction, next_mask)
            if not bool(self.mask.all()):
                view = copy.copy(self.coarse)
                view._step_index = self.coarse.step_index - 1
                view.sigmas = self.coarse.sigmas.clone()
                view.sigmas[view.step_index + 1] = self.template.sigmas[step + 1]
                intermediate = view.multistep_uni_p_bh_update(
                    model_output=view.model_outputs[-1], sample=self.anchor, order=view.this_order,
                )
                result = torch.where(self.mask, result, intermediate)
            return result

    torch.manual_seed(3)
    context = SimpleNamespace()
    stage = TinyStage(ActualWanTinyModel(context), context)
    experiment = ChaiHSAExperiment(tmp_path, [3], [0, 1, 2], context_getter=lambda: context,
                                   eating_fractions=(.75, .50, .25))
    experiment.install(stage)
    try:
        tiny_run(experiment, stage, new_scheduler(scheduler_class), 'source')
        deferred, _ = tiny_run(experiment, stage, new_scheduler(scheduler_class), 'hybrid', torch.tensor([6.0]))
        deferred_trace = stage.latent_trace
        monkeypatch.setattr(runtime, 'MultirateUniPC', EagerReferenceMultirate)
        eager, _ = tiny_run(experiment, stage, new_scheduler(scheduler_class), 'hybrid', torch.tensor([6.0]))
        torch.testing.assert_close(deferred, eager, rtol=0, atol=0)
        different_inactive_states = 0
        for step, ((actual, active), (expected, expected_active)) in enumerate(zip(deferred_trace, stage.latent_trace)):
            assert torch.equal(active, expected_active)
            if step + 1 in FULL_STEPS or step + 1 == 50:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            else:
                active = active.expand_as(actual)
                torch.testing.assert_close(actual[active], expected[active], rtol=0, atol=0)
                different_inactive_states += int(not torch.equal(actual[~active], expected[~active]))
        assert different_inactive_states > 0
    finally:
        experiment.close()

"""Experiment-local CHAI attention hooks and multirate Wan UniPC sampling.

No SGLang classes are modified on disk. Only a single eager worker is supported.
All step indices in this module are zero-based; audit files use one-based steps.
"""

from __future__ import annotations

import copy
import inspect
import math
from collections import Counter
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F


NUM_STEPS = 50
FULL_STEPS = (0, 1, 5, 10, *range(15, NUM_STEPS))
MASK_STEPS = (1, 5, 10)
INJECT_STEPS = tuple(range(1, 16))


def eating_token_positions(tokenizer, prompt):
    """Resolve the actual T5 positions, including special-token offsets."""
    encoded = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=512)
    ids = encoded["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    phrase = tokenizer("eating", add_special_tokens=False)["input_ids"]
    if hasattr(phrase, "tolist"):
        phrase = phrase.tolist()
    if phrase and isinstance(phrase[0], list):
        phrase = phrase[0]
    matches = [i for i in range(len(ids) - len(phrase) + 1)
               if ids[i:i + len(phrase)] == phrase]
    if not phrase or len(matches) != 1:
        raise ValueError(f"Expected exactly one tokenized 'eating' in {prompt!r}; matches={matches}")
    positions = list(range(matches[0], matches[0] + len(phrase)))
    return positions, tokenizer.convert_ids_to_tokens(ids)


@torch.no_grad()
def eating_attention_scores(q, k, positions, chunk_size=256, head_stride=2):
    """Mean P(eating | video query), with the actual full text softmax denominator.

    Chunking avoids materializing [heads, all video tokens, all text tokens].
    q/k have already received Wan's Q/K normalization in cross-attention.
    """
    if q.shape[0] != 1 or k.shape[0] != 1:
        raise ValueError("This experiment supports batch size 1 only")
    if not positions or min(positions) < 0 or max(positions) >= k.shape[1]:
        raise ValueError("Piano text positions are outside the encoded context")
    keys = k[:, :, ::head_stride].float().transpose(1, 2).transpose(-1, -2)
    scores = []
    for start in range(0, q.shape[1], chunk_size):
        queries = q[:, start:start + chunk_size, ::head_stride].float().transpose(1, 2)
        with torch.autocast(device_type=q.device.type, enabled=False):
            weights = (queries @ keys * (q.shape[-1] ** -0.5)).softmax(dim=-1)
            scores.append(weights[..., positions].sum(dim=-1).mean(dim=1).squeeze(0))
    return torch.cat(scores)


def _eating_frame_weights(scores, grid):
    """Nonnegative spatial weights, with an explicit uniform zero-frame fallback."""
    if (len(grid) != 3 or min(grid) < 1 or scores.numel() != math.prod(grid)
            or not torch.isfinite(scores).all() or bool((scores < 0).any())):
        raise ValueError("Invalid cross-attention scores")
    frames, height, width = grid
    flat = scores.reshape(frames, height * width).double()
    return torch.where(flat.sum(dim=1, keepdim=True) > 0, flat, torch.ones_like(flat))


def normalized_spatial_attention(scores, grid):
    """Normalize eating scores over spatial patches independently in each frame."""
    weights = _eating_frame_weights(scores, grid)
    return (weights / weights.sum(dim=1, keepdim=True)).reshape(grid)


def select_eating_mask(scores, grid, fraction, spatial_radius=0, temporal_radius=0):
    """Smallest highest-score prefix reaching the requested mass in each frame."""
    if not 0 < fraction <= 1 or min(spatial_radius, temporal_radius) < 0:
        raise ValueError("Invalid attention-mass fraction or dilation radius")
    weights = _eating_frame_weights(scores, grid)
    values, indices = weights.sort(dim=1, descending=True, stable=True)
    # Equivalent to cumsum(weights / sum(weights)) >= fraction. Comparing in
    # raw-weight units avoids an extra normalization-roundoff boundary error.
    cumulative = values.cumsum(dim=1)
    preceding = torch.cat((torch.zeros_like(cumulative[:, :1]), cumulative[:, :-1]), dim=1)
    keep = preceding < fraction * weights.sum(dim=1, keepdim=True)
    if fraction == 1:
        keep = values > 0  # Retain every positive weight, including tiny tails.
    mask = torch.zeros_like(weights, dtype=torch.bool).scatter_(1, indices, keep)
    frames, height, width = grid
    mask = mask.reshape(1, 1, frames, height, width).float()
    if spatial_radius or temporal_radius:
        mask = F.max_pool3d(
            mask, kernel_size=(2 * temporal_radius + 1, 2 * spatial_radius + 1,
                               2 * spatial_radius + 1),
            stride=1, padding=(temporal_radius, spatial_radius, spatial_radius),
        )
    return mask.reshape(-1).bool()


def latent_mask(token_mask, grid, patch_size):
    """Map Wan patch tokens back to [1, 1, latent T, latent H, latent W]."""
    mask = token_mask.reshape(grid)
    for axis, repeat in enumerate(patch_size):
        mask = mask.repeat_interleave(repeat, dim=axis)
    return mask[None, None]


def schedule_subset(template, indices):
    """Use an exact subset of already shifted sigmas; never shift them again."""
    result = copy.copy(template)
    device = template.sigmas.device
    index = torch.tensor(indices, device=device, dtype=torch.long)
    result.sigmas = torch.cat((template.sigmas.index_select(0, index), template.sigmas[-1:]))
    tindex = index.to(template.timesteps.device)
    result.timesteps = template.timesteps.index_select(0, tindex).clone()
    result.num_inference_steps = len(indices)
    result.model_outputs = [None] * result.config.solver_order
    result.timestep_list = [None] * result.config.solver_order
    result.lower_order_nums = 0
    result.last_sample = None
    result._step_index = None
    result._begin_index = 0
    result.this_order = 0
    if result.solver_p is not None or result.config.use_dynamic_shifting:
        raise ValueError("Only native, statically scheduled FlowUniPC is supported")
    return result


def predict_coarse_endpoint(scheduler, anchor):
    """Read-only UniP prediction to the next full-evaluation noise level.

    scheduler.step() has already committed that evaluation, so its step index
    points to the next coarse evaluation. Its original coarse sigma grid already
    specifies the destination. No intermediate destination is constructed, and
    neither histories nor the original schedule are mutated.
    """
    if scheduler.step_index is None or scheduler.step_index < 1:
        raise RuntimeError("A coarse evaluation must be committed before predicting its endpoint")
    view = copy.copy(scheduler)
    view._step_index = scheduler.step_index - 1
    return view.multistep_uni_p_bh_update(
        model_output=view.model_outputs[-1], sample=anchor, order=view.this_order,
    )


class MultirateUniPC:
    """Fine eating history, coarse history, and deferred inactive-latent updates.

    Fine history values for inactive coordinates are never consumed. Whenever
    the active mask expands, restart the fine solver at the current full step
    using its fresh prediction; this avoids relabeling stale predictions as new
    evaluations. Coarse history is always based on genuine full evaluations.
    """

    def __init__(self, template, full_steps=FULL_STEPS):
        self.template = template
        self.num_steps = len(template.timesteps)
        self.full_steps = tuple(full_steps)
        if (self.full_steps[0] != 0 or self.full_steps[-1] != self.num_steps - 1
                or tuple(sorted(set(self.full_steps))) != self.full_steps):
            raise ValueError("Full steps must be sorted, unique, and cover both endpoints")
        self.fine = schedule_subset(template, list(range(self.num_steps)))
        self.coarse = schedule_subset(template, self.full_steps)
        self.mask = None
        self.anchor = None
        self.anchor_step = None
        self.events = []
        self.next_step = 0

    def advance(self, step, sample, prediction, next_mask):
        if step != self.next_step:
            raise RuntimeError(f"Unexpected scheduler step {step}; expected {self.next_step}")
        if self.mask is None:
            self.mask = torch.ones_like(next_mask, dtype=torch.bool)
        old_mask = self.mask
        full = step in self.full_steps
        if not full and not torch.equal(next_mask, old_mask):
            raise RuntimeError("The eating mask must remain frozen between full evaluations")

        fine_next = self.fine.step(
            prediction, self.template.timesteps[step], sample, return_dict=False,
        )[0]
        restarted = False
        if full:
            self.coarse.step(
                prediction, self.template.timesteps[step], sample, return_dict=False,
            )
            # Each group uses the corrector corresponding to its inbound path.
            corrected = torch.where(old_mask, self.fine.last_sample, self.coarse.last_sample)
            self.coarse.last_sample = corrected
            self.anchor = corrected
            self.anchor_step = step
            if bool((next_mask & ~old_mask).any()):
                self.fine = schedule_subset(self.template, list(range(step, self.num_steps)))
                fine_next = self.fine.step(
                    prediction, self.template.timesteps[step], corrected, return_dict=False,
                )[0]
                restarted = True
            self.mask = next_mask.clone()

        # Partial forwards only consume active-token latents and cached K/V.
        # Keep inactive coordinates at the corrected full anchor until the next
        # input is a genuine full evaluation (or the terminal clean latent).
        endpoint_due = step + 1 in self.full_steps or step + 1 == self.num_steps
        coarse_predictor_called = False
        if bool(self.mask.all()):
            result = fine_next
            inactive_update = "all_tokens_active"
        elif endpoint_due:
            coarse_next = predict_coarse_endpoint(self.coarse, self.anchor)
            result = torch.where(self.mask, fine_next, coarse_next)
            inactive_update = "advanced_to_coarse_endpoint"
            coarse_predictor_called = True
        else:
            result = torch.where(self.mask, fine_next, self.anchor)
            inactive_update = "held_at_full_anchor"
        self.events.append(dict(
            step=step + 1, full=full, coarse_anchor=self.anchor_step + 1,
            coarse_commits=self.coarse.step_index, fine_history_restarted=restarted,
            inactive_update=inactive_update, coarse_predictor_called=coarse_predictor_called,
        ))
        self.next_step += 1
        return result


class ChaiHSAExperiment:
    def __init__(self, output_dir, eating_positions, mask_layers, eating_fraction=None,
                 spatial_radius=0, temporal_radius=0, score_chunk=256, head_stride=2,
                 context_getter=None, eating_fractions=(0.90, 0.90, 0.90)):
        self.output_dir = Path(output_dir)
        self.eating_positions = eating_positions
        self.mask_layers = set(mask_layers)
        self.eating_fractions = ((eating_fraction,) * len(MASK_STEPS) if eating_fraction is not None
                              else tuple(eating_fractions))
        if (len(self.eating_fractions) != len(MASK_STEPS)
                or not all(0 < fraction <= 1 for fraction in self.eating_fractions)):
            raise ValueError("Provide three phase attention-mass fractions in (0, 1]")
        self.spatial_radius = spatial_radius
        self.temporal_radius = temporal_radius
        self.score_chunk = score_chunk
        self.head_stride = head_stride
        self.context_getter = context_getter
        self.source_kv = {}
        self.target_kv = {}
        self.handles = []
        self.original_step = None
        self.mode = "off"

    def context(self):
        if self.context_getter is not None:
            return self.context_getter()
        from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
        return get_forward_context()

    def begin_run(self, mode):
        if mode not in ("source", "hybrid", "dense"):
            raise ValueError(mode)
        self.mode = mode
        self.target_kv.clear()
        if mode == "source":
            self.source_kv.clear()
        self.step = None
        self.grid = None
        self.token_mask = None
        self.active_indices = None
        self.score_sum = None
        self.score_count = 0
        self.solver = None
        self.calls = set()
        self.mask_events = []
        self.attention_events = []
        self.counts = Counter()

    def begin_step(self, step, latents, patch_size):
        self.step = step
        self.patch_size = tuple(patch_size)
        grid = tuple(size // patch for size, patch in zip(latents.shape[-3:], patch_size))
        if any(size % patch for size, patch in zip(latents.shape[-3:], patch_size)):
            raise ValueError("Latent dimensions must be divisible by the patch size")
        if self.grid is not None and self.grid != grid:
            raise RuntimeError("Latent grid changed within a generation")
        self.grid = grid
        self.num_tokens = math.prod(grid)
        self.partial = self.mode == "hybrid" and step not in FULL_STEPS
        if self.partial:
            if self.token_mask is None:
                raise RuntimeError("A partial step has no eating mask")
            self.active_indices = self.token_mask.nonzero(as_tuple=True)[0]
        else:
            self.active_indices = None
        self.score_sum, self.score_count = None, 0

    def finish_mask(self, device):
        if self.step in MASK_STEPS and self.mode == "hybrid":
            if self.score_count != len(self.mask_layers):
                raise RuntimeError(f"Expected {len(self.mask_layers)} attention probes, got {self.score_count}")
            scores = self.score_sum / self.score_count
            fraction = self.eating_fractions[MASK_STEPS.index(self.step)]
            self.token_mask = select_eating_mask(
                scores, self.grid, fraction, self.spatial_radius, self.temporal_radius,
            )
            spatial_mass = normalized_spatial_attention(scores, self.grid)
            frame_masks = self.token_mask.reshape(self.grid)
            retained_mass = (spatial_mass * frame_masks).flatten(1).sum(dim=1)
            tokens_per_frame = frame_masks.flatten(1).sum(dim=1)
            zero_frames = (scores.reshape(self.grid[0], -1).sum(dim=1) == 0).nonzero(as_tuple=True)[0]
            import numpy as np
            directory = self.output_dir / "masks"
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                directory / f"step_{self.step + 1:02d}.npz",
                scores=scores.reshape(self.grid).detach().float().cpu().numpy(),
                normalized_spatial_attention=spatial_mass.detach().float().cpu().numpy(),
                mask=self.token_mask.reshape(self.grid).cpu().numpy(),
            )
            self.mask_events.append(dict(
                step=self.step + 1, active_tokens=int(self.token_mask.sum()),
                total_tokens=self.num_tokens, active_fraction=float(self.token_mask.float().mean()),
                requested_attention_mass=fraction,
                selected_tokens_per_frame=tokens_per_frame.cpu().tolist(),
                retained_attention_mass_per_frame=retained_mass.cpu().tolist(),
                zero_attention_frames=zero_frames.cpu().tolist(),
                layers=[i + 1 for i in sorted(self.mask_layers)],
            ))
        elif self.token_mask is None or self.step >= 15:
            self.token_mask = torch.ones(self.num_tokens, dtype=torch.bool, device=device)
        return latent_mask(self.token_mask, self.grid, self.patch_size)

    def block_pre_hook(self, index):
        signature = None

        def hook(module, args, kwargs):
            nonlocal signature
            if self.mode == "off":
                return None
            context = self.context()
            if getattr(context.forward_batch, "is_warmup", False):
                raise RuntimeError("Warmup must be disabled for this experiment")
            call = (self.step, bool(context.forward_batch.is_cfg_negative), index)
            if call in self.calls or int(context.current_timestep) != self.step:
                raise RuntimeError(f"Unexpected/duplicate transformer block invocation: {call}")
            self.calls.add(call)
            self.counts["block_calls"] += 1
            if not self.partial:
                self.counts["evaluated_token_blocks"] += self.num_tokens
                return None
            # Wan passes rope_cos_sin_cache by keyword. Bind by the actual
            # forward signature so positional, keyword, and default arguments
            # are all handled without assuming a particular calling convention.
            if signature is None:
                signature = inspect.signature(module.forward)
            try:
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
            except TypeError as error:
                raise RuntimeError(
                    f"Cannot bind Wan block {index} call: {len(args)} positional "
                    f"arguments, keywords={list(kwargs)}, signature={signature}"
                ) from error
            hidden = bound.arguments["hidden_states"]
            temb = bound.arguments["temb"]
            freqs = bound.arguments["freqs_cis"]
            rope_cache = bound.arguments["rope_cos_sin_cache"]
            if hidden.ndim != 3 or temb.ndim != 3:
                raise RuntimeError("Only the Wan2.1 T2V block layout is supported")
            if index == 0:
                hidden = hidden.index_select(1, self.active_indices)
            elif hidden.shape[1] != self.active_indices.numel():
                raise RuntimeError("Active token sequence was lost between blocks")
            # Preserve original 3D positions, rather than renumbering the subset.
            freqs = tuple(freq.index_select(0, self.active_indices) for freq in freqs)
            if rope_cache is not None:
                rope_cache = rope_cache.index_select(0, self.active_indices)
            self.counts["evaluated_token_blocks"] += self.active_indices.numel()
            bound.arguments["hidden_states"] = hidden
            bound.arguments["freqs_cis"] = freqs
            bound.arguments["rope_cos_sin_cache"] = rope_cache
            return bound.args, bound.kwargs
        return hook

    def last_block_hook(self, module, args, output):
        if self.mode != "off" and self.partial:
            # The stock output head/unpatchifier expects a full sequence. Values
            # outside the mask are discarded by the regional scheduler.
            full = output.new_zeros(output.shape[0], self.num_tokens, output.shape[-1])
            return full.index_copy_(1, self.active_indices, output)
        return None

    def self_attention_hook(self, index):
        def hook(module, args):
            if self.mode == "off":
                return None
            q, k, v = args
            negative = bool(self.context().forward_batch.is_cfg_negative)
            expected = self.active_indices.numel() if self.partial else self.num_tokens
            if q.shape[1] != expected:
                raise RuntimeError(f"Block {index} evaluated {q.shape[1]} queries, expected {expected}")
            if self.mode == "source":
                if index == 0 and self.step in INJECT_STEPS:
                    self.source_kv[(self.step, negative)] = (k.detach().clone(), v.detach().clone())
                    self.counts["source_captures"] += 1
                return None
            if index == 0 and self.step in INJECT_STEPS:
                saved = self.source_kv.get((self.step, negative))
                if saved is None:
                    raise RuntimeError("Missing matching-noise source K/V")
                if any(a.device != b.device or a.dtype != b.dtype or a.shape[2:] != b.shape[2:]
                       for a, b in zip((k, v), saved)) or saved[0].shape[1] != self.num_tokens:
                    raise RuntimeError("Source/target K/V mismatch")
                self.counts["source_injections"] += 1
                self.attention_events.append(dict(
                    step=self.step + 1, layer=1, negative=negative,
                    queries=q.shape[1], context_tokens=self.num_tokens,
                    context="matching_noise_source", cache_step=self.step + 1,
                ))
                return q, saved[0], saved[1]
            if self.mode != "hybrid" or index == 0:
                return None
            cache_key = (index, negative)
            if not self.partial:
                self.target_kv[cache_key] = (k.detach().clone(), v.detach().clone(), self.step)
                self.counts["target_full_kv_refreshes"] += 1
                return None
            if cache_key not in self.target_kv:
                raise RuntimeError("A partial step has no target full-step K/V cache")
            full_k, full_v, full_step = self.target_kv[cache_key]
            full_k.index_copy_(1, self.active_indices, k)
            full_v.index_copy_(1, self.active_indices, v)
            self.counts["partial_kv_uses"] += 1
            self.attention_events.append(dict(
                step=self.step + 1, layer=index + 1, negative=negative,
                queries=q.shape[1], context_tokens=self.num_tokens,
                context="fresh_eating_and_cached_target", cache_step=full_step + 1,
            ))
            return q, full_k, full_v
        return hook

    def cross_attention_hook(self, index):
        def hook(module, args):
            if (self.mode != "hybrid" or self.step not in MASK_STEPS
                    or bool(self.context().forward_batch.is_cfg_negative)):
                return None
            q, k, _ = args
            scores = eating_attention_scores(
                q, k, self.eating_positions, self.score_chunk, self.head_stride,
            )
            self.score_sum = scores if self.score_sum is None else self.score_sum + scores
            self.score_count += 1
            return None
        return hook

    def install(self, stage):
        self.stage = stage
        blocks = stage.transformer.blocks
        if not self.mask_layers or min(self.mask_layers) < 0 or max(self.mask_layers) >= len(blocks):
            raise ValueError("Mask layers are outside the model")
        for index, block in enumerate(blocks):
            self.handles.append(block.register_forward_pre_hook(self.block_pre_hook(index), with_kwargs=True))
            self.handles.append(block.attn1.register_forward_pre_hook(self.self_attention_hook(index)))
            if index in self.mask_layers:
                self.handles.append(block.attn2.attn.register_forward_pre_hook(self.cross_attention_hook(index)))
        self.handles.append(blocks[-1].register_forward_hook(self.last_block_hook))
        self.original_step = stage._run_denoising_step
        experiment = self

        def run_step(bound_stage, ctx, step, batch, server_args):
            experiment.begin_step(step.step_index, ctx.latents, bound_stage.transformer.patch_size)
            if step.step_index == 0:
                signature = (tuple(ctx.latents.shape), ctx.scheduler.sigmas.detach().cpu().tolist())
                if experiment.mode == "source":
                    experiment.source_signature = signature
                elif signature != experiment.source_signature:
                    raise RuntimeError("Source and target latent grids/noise schedules must match exactly")
            if experiment.mode != "hybrid":
                return experiment.original_step(ctx, step, batch, server_args)
            if batch.image_latent is not None:
                raise ValueError("Only Wan2.1 T2V without image latents is supported")
            # PipelineConfig creates a guidance tensor by default, including
            # for Wan2.1. Wan accepts and ignores it; pass it through unchanged
            # just like the stock denoising stage instead of rejecting the run.
            if experiment.solver is None:
                if len(ctx.timesteps) != NUM_STEPS:
                    raise ValueError("The agreed schedule requires 50 steps")
                experiment.solver = MultirateUniPC(ctx.scheduler)
            timestep = bound_stage.expand_timestep_before_forward(
                batch, server_args, step.t_device, ctx.target_dtype,
                ctx.seq_len, ctx.reserved_frames_mask,
            )
            model_input = ctx.scheduler.scale_model_input(ctx.latents.to(ctx.target_dtype), step.t_device)
            prediction = bound_stage._predict_noise_with_cfg(
                current_model=step.current_model, latent_model_input=model_input,
                timestep=timestep, batch=batch, timestep_index=step.step_index,
                attn_metadata=step.attn_metadata, target_dtype=ctx.target_dtype,
                current_guidance_scale=step.current_guidance_scale, cfg_policy=ctx.cfg_policy,
                cfg_gate_state=ctx.extra.get("cfg_gate_state"), server_args=server_args,
                guidance=ctx.guidance, latents=ctx.latents,
            )
            mask = experiment.finish_mask(ctx.latents.device)
            ctx.latents = experiment.solver.advance(step.step_index, ctx.latents, prediction, mask)
            ctx.latents = bound_stage.post_forward_for_ti2v_task(
                batch, server_args, ctx.reserved_frames_mask, ctx.latents, ctx.z,
            )
        stage._run_denoising_step = MethodType(run_step, stage)

    def audit(self, num_layers):
        expected = {(s, negative, layer) for s in range(NUM_STEPS)
                    for negative in (False, True) for layer in range(num_layers)}
        if self.calls != expected:
            raise RuntimeError("Not every expected step/CFG branch/block was executed exactly once")
        if len(self.source_kv) != 2 * len(INJECT_STEPS):
            raise RuntimeError("Source cache is incomplete")
        if self.mode == "source" and self.counts["source_captures"] != 30:
            raise RuntimeError("Incorrect source capture count")
        if self.mode != "source" and self.counts["source_injections"] != 30:
            raise RuntimeError("Incorrect target injection count")
        if self.mode == "hybrid":
            if [m["step"] for m in self.mask_events] != [2, 6, 11]:
                raise RuntimeError("Mask refresh schedule was not followed")
            if self.solver.next_step != NUM_STEPS:
                raise RuntimeError("Regional scheduler did not finish")
            if (self.counts["target_full_kv_refreshes"] != 2 * len(FULL_STEPS) * (num_layers - 1)
                    or self.counts["partial_kv_uses"] != 2 * (NUM_STEPS - len(FULL_STEPS)) * (num_layers - 1)):
                raise RuntimeError("Unexpected full/partial target K/V cache counts")
            for event in self.attention_events:
                if event["context"] == "fresh_eating_and_cached_target":
                    expected_anchor = max(s for s in FULL_STEPS if s < event["step"] - 1) + 1
                    if event["cache_step"] != expected_anchor:
                        raise RuntimeError("Inactive K/V did not come from the most recent full step")
        dense_work = 2 * NUM_STEPS * num_layers * self.num_tokens
        return dict(
            mode=self.mode, counts=dict(self.counts), masks=self.mask_events,
            full_steps=[s + 1 for s in (FULL_STEPS if self.mode == "hybrid" else range(NUM_STEPS))],
            injection_steps=[s + 1 for s in INJECT_STEPS],
            sigmas=self.source_signature[1],
            transformer_token_compute_fraction=self.counts["evaluated_token_blocks"] / dense_work,
            attention=self.attention_events,
            scheduler=[] if self.solver is None else self.solver.events,
            source_cache_bytes=sum(t.numel() * t.element_size()
                                   for pair in self.source_kv.values() for t in pair),
            target_cache_bytes=sum(t.numel() * t.element_size()
                                   for k, v, _ in self.target_kv.values() for t in (k, v)),
        )

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        if self.original_step is not None:
            self.stage._run_denoising_step = self.original_step
        self.source_kv.clear()
        self.target_kv.clear()
        self.solver = None
        self.mode = "off"

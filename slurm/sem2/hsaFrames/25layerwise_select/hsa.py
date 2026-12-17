#!/usr/bin/env python3
"""Frame-level HSA-25 with fresh selection at every partial-step layer.

Run: sbatch slurm/sem2/hsaFrames/25layerwise_select/run_hsa.sh [dynamic|motion|random|off]
Each layer selects ceil(latent_frames / 6) whole frames. Dynamic ranks relative
changes in dense layer inputs since the preceding step. Motion applies the
SemCache adjacent-frame metric to current dense layer input features. Random
samples independently per layer and partial step. CFG shares each layer's
subset; dense hidden-state, input-history and K/V caches remain branch-local.
"""

import argparse
import math
import os
import sys
from contextlib import contextmanager
from types import MethodType

import torch


def euler_step(
    scheduler, model_output, timestep, sample, return_dict=False, generator=None
):
    """Replace integration only; retain Wan's schedule and step-index handling."""
    if return_dict:
        raise ValueError("The HSA experiment uses scheduler tuple outputs only")
    if scheduler.step_index is None:
        scheduler._init_step_index(timestep)
    i = scheduler.step_index
    dt = scheduler.sigmas[i + 1] - scheduler.sigmas[i]
    result = (sample.float() + dt * model_output.float()).to(model_output.dtype)
    scheduler._step_index += 1
    return (result,)


def patchify(velocity):
    """Inverse of Wan's [1, 2, 2] output unpatchification, including channel order."""
    b, c, f, h, w = velocity.shape
    return (
        velocity.reshape(b, c, f, h // 2, 2, w // 2, 2)
        .permute(0, 2, 3, 5, 4, 6, 1)
        .reshape(b, f * (h // 2) * (w // 2), 4 * c)
    )


def temporal_motion_scores(frames, epsilon=1e-8):
    """SemCache's adjacent-frame metric on [batch, frames, features] inputs.

    Features flatten spatial tokens and hidden channels. Frame 0 inherits the
    first pair's score. A single frame has zero temporal motion. Use FP32.
    """
    if frames.ndim != 3 or frames.shape[1] < 1:
        raise ValueError("Motion scoring requires [batch, frames, features]")
    frames = frames.float()
    if frames.shape[1] == 1:
        return frames.new_zeros(frames.shape[:2])
    norms = torch.linalg.vector_norm(frames, dim=-1)
    delta = torch.linalg.vector_norm(frames[:, 1:] - frames[:, :-1], dim=-1)
    pairs = delta / (norms[:, 1:] + norms[:, :-1] + epsilon)
    return torch.cat((pairs[:, :1], pairs), dim=1)


class HSAState:
    """Layer-local selection with dense branch-local hidden and K/V caches."""

    def __init__(self, mode, seed, frame_count, tokens_per_frame, num_steps=20):
        if num_steps != 20 or mode not in ("off", "dynamic", "random", "motion"):
            raise ValueError("Frame-layerwise HSA-25 requires 20 steps and off/dynamic/random/motion")
        if frame_count < 1 or tokens_per_frame < 1:
            raise ValueError("Frame count and tokens per frame must be positive")
        self.mode = mode
        self.num_steps = num_steps
        self.margin = 2
        self.frame_count = frame_count
        self.tokens_per_frame = tokens_per_frame
        self.token_count = frame_count * tokens_per_frame
        self.keep_frame_count = math.ceil(frame_count / 6)
        self.keep_count = self.keep_frame_count * tokens_per_frame
        self.step = 0
        self.active = None
        self.cache = {}
        self.previous_inputs = {}
        self.selections = {}
        self.selected_step = None
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.finite = None
        self.counts = []
        self.observed_count = None
        self.observed_counts = {}

    def full_step(self):
        return (
            self.mode == "off"
            or self.step < self.margin
            or self.step >= self.num_steps - self.margin
            or self.step % 4 == 0
        )

    def frame_vectors(self, hidden):
        """Flatten spatial tokens and hidden channels within each latent frame."""
        if hidden.ndim != 3 or hidden.shape[:2] != (1, self.token_count):
            raise ValueError("Layerwise HSA requires a dense single-sample token grid")
        return hidden.float().reshape(1, self.frame_count, -1)

    def expand_frames(self, frames):
        offsets = torch.arange(self.tokens_per_frame, device=frames.device)
        return (frames.sort().values[:, None] * self.tokens_per_frame + offsets).flatten()

    def select_active(self, layer, branch, hidden):
        """Select per layer/partial step from the first visiting CFG branch.

        Both branches reuse membership, while dynamic input history remains
        branch-local and is updated on full AND partial steps.
        """
        if hidden.ndim != 3 or hidden.shape[:2] != (1, self.token_count):
            raise ValueError("Layerwise HSA requires a dense single-sample token grid")
        if self.selected_step != self.step:
            self.selections.clear()
            self.observed_counts.clear()
            self.selected_step = self.step
        key = (layer, branch)
        active = None
        if not self.full_step():
            if layer not in self.selections:
                if self.mode == "random":
                    frames = torch.randperm(
                        self.frame_count, generator=self.generator
                    )[: self.keep_frame_count].to(hidden.device)
                else:
                    current = self.frame_vectors(hidden)
                    if self.mode == "motion":
                        scores = temporal_motion_scores(current)[0]
                    else:
                        previous = self.previous_inputs.get(key)
                        if previous is None:
                            raise RuntimeError("Dynamic selection needs a prior full-step input")
                        previous = self.frame_vectors(previous)
                        scores = (current - previous).abs().sum(-1)
                        scores = (scores / current.abs().sum(-1).clamp_min(1e-8))[0]
                    # Accumulate on-device; avoid a host/GPU synchronization at
                    # every partial layer. The request's final check rejects it.
                    finite = torch.isfinite(scores).all()
                    self.finite = finite if self.finite is None else self.finite & finite
                    frames = scores.argsort(descending=True, stable=True)[: self.keep_frame_count]
                self.selections[layer] = self.expand_frames(frames)
            active = self.selections[layer]
        if self.mode == "dynamic":
            if key not in self.previous_inputs:
                self.previous_inputs[key] = hidden.clone()
            else:
                self.previous_inputs[key].copy_(hidden)
        return active

    def observe(self, velocity):
        finite = torch.isfinite(velocity).all()
        self.finite = finite if self.finite is None else self.finite & finite

    def update(self, key, value):
        if self.active is None:
            if key not in self.cache:
                self.cache[key] = value.clone()
            else:
                self.cache[key].copy_(value)
        else:
            if key not in self.cache:
                raise RuntimeError("Partial computation needs a full cache")
            self.cache[key].index_copy_(1, self.active, value)
        return self.cache[key]

    @contextmanager
    def hooks(self, model, branch):
        handles = []

        def before_block(block, args, kwargs):
            hidden = args[0]
            if hidden.ndim != 3 or hidden.shape[:2] != (1, self.token_count):
                raise ValueError("Layerwise HSA requires a dense single-sample token grid")
            self.active = self.select_active(block, branch(), hidden)
            self.observed_count = (
                self.token_count if self.active is None else self.active.numel()
            )
            self.observed_counts[(block, branch())] = self.observed_count
            if self.active is not None:
                freqs = tuple(t.index_select(0, self.active) for t in args[3])
                rope = kwargs.get("rope_cos_sin_cache")
                kwargs = {
                    **kwargs,
                    "rope_cos_sin_cache": (
                        None if rope is None else rope.index_select(0, self.active)
                    ),
                }
                args = (hidden.index_select(1, self.active), *args[1:3], freqs)
            return args, kwargs

        def before_attention(attention, args):
            q, k, v = args
            cached_k = self.update((attention, branch(), "k"), k)
            cached_v = self.update((attention, branch(), "v"), v)
            return (q, cached_k, cached_v) if self.active is not None else args

        def after_block(block, args, output):
            # Restore the complete token grid so the next block can choose anew.
            cached = self.update((block, branch(), "hidden"), output)
            return cached if self.active is not None else output

        def before_projection(projection, args):
            # The final block's subset also drives the output projection.
            if self.active is not None:
                return (args[0].index_select(1, self.active), *args[1:])
            return args

        def after_projection(projection, args, output):
            velocity, bias = output
            cached = self.update((projection, branch(), "velocity"), velocity)
            return (cached, bias) if self.active is not None else output

        try:
            for block in model.blocks:
                handles.append(block.register_forward_pre_hook(before_block, with_kwargs=True))
                handles.append(block.attn1.register_forward_pre_hook(before_attention))
                handles.append(block.register_forward_hook(after_block))
            handles.append(model.proj_out.register_forward_pre_hook(before_projection))
            handles.append(model.proj_out.register_forward_hook(after_projection))
            yield
        finally:
            for handle in handles:
                handle.remove()
            self.cache.clear()
            self.previous_inputs.clear()
            self.selections.clear()
            self.observed_counts.clear()
            self.active = None



def validate(stage, batch, args, num_steps=20):
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformer3DModel
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

    model = stage.transformer
    if (
        not isinstance(model, WanTransformer3DModel)
        or model.hidden_size != 1536
        or model.in_channels != 16
    ):
        raise ValueError("HSA supports Wan2.1-T2V-1.3B only")
    if stage.transformer_2 is not None or args.num_gpus != 1:
        raise ValueError("HSA requires one GPU and one transformer")
    if any(
        (getattr(args, key, None) or 1) != 1
        for key in ("tp_size", "sp_degree", "dp_size", "ulysses_degree", "ring_degree")
    ):
        raise ValueError("HSA does not support distributed parallelism")
    if (
        args.enable_cfg_parallel
        or args.enable_torch_compile
        or args.enable_breakable_cuda_graph
    ):
        raise ValueError(
            "HSA requires eager execution without parallel CFG or CUDA graphs"
        )
    if stage.attn_backend.get_enum() != AttentionBackendEnum.FA:
        raise ValueError("HSA requires dense FlashAttention (--attention-backend fa)")
    if batch.enable_teacache or batch.enable_spectrum or stage._cache_dit_requested():
        raise ValueError(
            "Disable TeaCache, Spectrum, and cache-dit for this experiment"
        )
    if float(os.environ.get("SGLANG_DIFFUSION_CFG_GATE_STEP", "1")) != 1:
        raise ValueError("Disable CFG gating for this experiment")
    if (
        getattr(batch, "progressive_mode", None) or "fullres"
    ) != "fullres" or batch.rollout:
        raise ValueError("HSA requires fixed-resolution generation without rollout")
    if args.dit_cpu_offload or args.dit_layerwise_offload:
        raise ValueError("Keep the transformer resident on the GPU for this experiment")
    if batch.latents.shape[0] != 1 or tuple(model.patch_size) != (1, 2, 2):
        raise ValueError("HSA requires batch size one and [1, 2, 2] patches")
    if batch.latents.shape[-1] % 2 or batch.latents.shape[-2] % 2:
        raise ValueError("HSA requires even latent spatial dimensions")
    if not batch.is_warmup and (
        batch.num_inference_steps != num_steps or len(batch.timesteps) != num_steps
    ):
        raise ValueError(
            f"This HSA preset requires exactly {num_steps} denoising steps"
        )


def install_hsa(mode, num_steps=20):
    if num_steps != 20 or mode not in ("off", "dynamic", "random", "motion"):
        raise ValueError("Frame-layerwise HSA-25 requires 20 steps and a supported mode")
    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
        DenoisingStage,
    )

    if getattr(DenoisingStage._denoise, "_hsa_installed", False):
        if (
            DenoisingStage._denoise._hsa_steps != num_steps
            or getattr(DenoisingStage._denoise, "_hsa_frames_mode", None) != f"layerwise:{mode}"
        ):
            raise ValueError("Run each HSA preset and mode in a separate process")
        return
    original_denoise = DenoisingStage._denoise

    def denoise(stage, batch, server_args):
        validate(stage, batch, server_args, num_steps)
        # Warmups use Euler too, but never install token hooks or retain statistics.
        scheduler = batch.scheduler
        old_step = scheduler.__dict__.get("step")
        seed = batch.seed[0] if isinstance(batch.seed, list) else batch.seed
        _, _, frames, height, width = batch.latents.shape
        state = HSAState(
            "off" if batch.is_warmup else mode,
            seed,
            frames,
            (height // 2) * (width // 2),
            num_steps=num_steps,
        )

        def step(
            scheduler, model_output, timestep, sample, return_dict=False, generator=None
        ):
            state.observe(model_output)
            result = euler_step(
                scheduler, model_output, timestep, sample, return_dict, generator
            )
            state.finite = state.finite & torch.isfinite(result[0]).all()
            count = state.token_count if state.full_step() else state.keep_count
            if state.mode != "off" and (
                {block for block, _ in state.observed_counts} != set(stage.transformer.blocks)
                or any(n != count for n in state.observed_counts.values())
            ):
                raise RuntimeError(
                    "HSA hooks did not execute the expected whole-frame count at every layer"
                )
            state.counts.append(count)
            state.step += 1
            return result

        scheduler.step = MethodType(step, scheduler)
        try:
            if state.mode == "off":
                result = original_denoise(stage, batch, server_args)
            else:
                with state.hooks(stage.transformer, lambda: batch.is_cfg_negative):
                    result = original_denoise(stage, batch, server_args)
            if not batch.is_warmup:
                if state.step != num_steps or not bool(state.finite):
                    raise RuntimeError(
                        "HSA generation has missing steps or nonfinite velocities/latents"
                    )
                fraction = sum(state.counts) / (num_steps * state.token_count)
                print(
                    f"HSA Frames layerwise mode={mode}; latent frames={state.frame_count}; "
                    f"tokens per frame={state.tokens_per_frame}; "
                    f"active frames per layer per step="
                    f"{[n // state.tokens_per_frame for n in state.counts]}; "
                    f"active tokens per layer per step={state.counts}",
                    flush=True,
                )
                print(
                    f"HSA Frames layerwise token-compute fraction={fraction:.6f} of {num_steps}-step grid; "
                    f"fraction of 40-step reference={fraction * num_steps / 40:.6f}; "
                    "all velocities/latents finite",
                    flush=True,
                )
            return result
        finally:
            if old_step is None:
                del scheduler.step
            else:
                scheduler.step = old_step

    denoise._hsa_installed = True
    denoise._hsa_steps = num_steps
    denoise._hsa_frames_mode = f"layerwise:{mode}"
    DenoisingStage._denoise = denoise


# Spawned SGLang GPU workers re-execute the entry point as __mp_main__.
if __name__ == "__mp_main__" and "HSA_FRAMES_LAYERWISE_MODE" in os.environ:
    install_hsa(os.environ["HSA_FRAMES_LAYERWISE_MODE"])


def main(num_steps=20, default_mode=None):
    parser = argparse.ArgumentParser(add_help=False)
    modes = ("off", "dynamic", "random", "motion")
    parser.add_argument(
        "--hsa-mode",
        choices=modes,
        default=default_mode or "dynamic",
    )
    options, remaining = parser.parse_known_args()
    os.environ["HSA_FRAMES_LAYERWISE_MODE"] = options.hsa_mode
    sys.argv[1:] = remaining
    install_hsa(options.hsa_mode, num_steps=num_steps)
    from sglang.cli.main import main as sglang_main

    sglang_main()


if __name__ == "__main__":
    main()

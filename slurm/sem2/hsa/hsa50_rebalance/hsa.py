#!/usr/bin/env python3
"""HSA-50 with rebalancing after every full-compute step, for eager, single-GPU Wan2.1-T2V-1.3B (40 steps).

Run on the cluster with ``sbatch slurm/sem2/hsa/hsa50_rebalance/run_hsa.sh`` or use the
normal SGLang CLI through this entry point, adding --hsa-mode off|dynamic|random:

    python slurm/sem2/hsa/hsa50_rebalance/hsa.py generate --hsa-mode dynamic \
        --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
        --prompt "a dog running happily" --num-inference-steps 40 \
        --attention-backend fa --enable-torch-compile false

Euler uses Wan's original sigma/timestep grid in every mode. Dynamic allocation
ranks changes between the latest two full-compute CFG-combined velocities.
Random mode resamples after every full-compute step. Membership stays fixed
between full steps. Partial-step cached velocities never drive rebalancing.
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


class HSAState:
    """One request's allocation, branch-local caches, and hook lifetime."""

    def __init__(self, mode, seed, token_count, num_steps=40):
        if num_steps not in (20, 40):
            raise ValueError("HSA supports the 20-step and 40-step presets only")
        if mode not in ("off", "dynamic", "random", "step-random") or (
            num_steps == 20 and mode not in ("off", "random")
        ):
            raise ValueError(
                "HSA-25 supports off/random; HSA-50 supports off/dynamic/random"
            )
        self.mode = mode
        self.num_steps = num_steps
        self.margin = num_steps // 10
        self.token_count = token_count
        self.step = 0
        self.active = None  # None means every token, in its original order.
        self.baseline = None
        self.cache = {}
        self.previous = None
        self.scores = None
        self.finite = None
        self.counts = []
        self.freqs = self.rope_cache = None
        self.observed_count = None
        self.rebalance_steps = []
        self.selected_step = None
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        if mode == "random":
            self.baseline = (
                torch.randperm(token_count, generator=self.generator)[
                    : math.ceil(0.16 * token_count)
                ]
                .sort()
                .values
            )

    def full_step(self):
        return (
            self.mode == "off"
            or self.step < self.margin
            or self.step >= self.num_steps - self.margin
            or self.step % 4 == 0
        )

    def select_active(self, device):
        if self.full_step():
            return None
        if self.mode == "step-random" and self.selected_step != self.step:
            self.baseline = (
                torch.randperm(self.token_count, generator=self.generator)[
                    : math.ceil(self.token_count / 6)
                ]
                .sort()
                .values
            )
            self.selected_step = self.step
        return self.baseline.to(device)

    def observe(self, velocity):
        """Called once per Euler step, after both CFG branches have been combined."""
        finite = torch.isfinite(velocity).all()
        self.finite = finite if self.finite is None else self.finite & finite
        if not self.full_step() or self.mode == "off":
            return
        if self.mode == "random":
            self.baseline = (
                torch.randperm(self.token_count, generator=self.generator)[
                    : math.ceil(0.16 * self.token_count)
                ]
                .sort()
                .values
            )
            self.rebalance_steps.append(self.step)
        elif self.mode == "dynamic":
            current = patchify(velocity).float()
            if self.previous is not None:
                scores = (current - self.previous).abs().sum(-1) / current.abs().sum(
                    -1
                ).clamp_min(1e-8)
                self.baseline = (
                    scores[0]
                    .topk(math.ceil(0.16 * self.token_count))
                    .indices.sort()
                    .values
                )
                self.rebalance_steps.append(self.step)
            self.previous = current.clone()

    def update(self, key, value):
        if self.active is None:
            if key not in self.cache:
                self.cache[key] = value.clone()
            else:
                self.cache[key].copy_(value)
        else:
            self.cache[key].index_copy_(1, self.active, value)
        return self.cache[key]

    @contextmanager
    def hooks(self, model, branch):
        """Gather once, keep all blocks compact, restore dense projected velocities."""
        handles = []

        def before_block(block, args, kwargs):
            if block is model.blocks[0]:
                hidden = args[0]
                if hidden.shape[:2] != (1, self.token_count):
                    raise ValueError("HSA requires one sample and a fixed token grid")
                self.active = self.select_active(hidden.device)
                self.observed_count = (
                    self.token_count if self.active is None else self.active.numel()
                )
                if self.active is not None:
                    self.freqs = tuple(t.index_select(0, self.active) for t in args[3])
                    rope = kwargs.get("rope_cos_sin_cache")
                    self.rope_cache = (
                        None if rope is None else rope.index_select(0, self.active)
                    )
                    args = (hidden.index_select(1, self.active), *args[1:])
            if self.active is not None:
                args = (*args[:3], self.freqs)
                kwargs = {**kwargs, "rope_cos_sin_cache": self.rope_cache}
            return args, kwargs

        def before_attention(attention, args):
            q, k, v = args
            cached_k = self.update((attention, branch(), "k"), k)
            cached_v = self.update((attention, branch(), "v"), v)
            return (q, cached_k, cached_v) if self.active is not None else args

        def after_projection(projection, args, output):
            velocity, bias = output
            cached = self.update((projection, branch(), "velocity"), velocity)
            return (cached, bias) if self.active is not None else output

        try:
            for block in model.blocks:
                handles.append(
                    block.register_forward_pre_hook(before_block, with_kwargs=True)
                )
                handles.append(block.attn1.register_forward_pre_hook(before_attention))
            handles.append(model.proj_out.register_forward_hook(after_projection))
            yield
        finally:
            for handle in handles:
                handle.remove()
            self.cache.clear()
            self.previous = self.scores = self.freqs = self.rope_cache = None


def validate(stage, batch, args, num_steps=40):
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


def install_hsa(mode, num_steps=40):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
        DenoisingStage,
    )

    if getattr(DenoisingStage._denoise, "_hsa_installed", False):
        if DenoisingStage._denoise._hsa_steps != num_steps:
            raise ValueError("Run each HSA preset in a separate process")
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
            frames * (height // 2) * (width // 2),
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
            count = state.token_count if state.full_step() else state.baseline.numel()
            if state.mode != "off" and state.observed_count != count:
                raise RuntimeError(
                    "HSA hook did not execute the expected active-token count"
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
                print(
                    f"HSA rebalanced after full steps (zero-based)={state.rebalance_steps}",
                    flush=True,
                )
                fraction = sum(state.counts) / (num_steps * state.token_count)
                print(
                    f"HSA mode={mode}; active tokens per step={state.counts}",
                    flush=True,
                )
                print(
                    f"HSA token-compute fraction={fraction:.6f} of {num_steps}-step grid; "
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
    DenoisingStage._denoise = denoise


# Spawned SGLang GPU workers re-execute the entry point as __mp_main__.
if __name__ == "__mp_main__" and "HSA_MODE" in os.environ:
    install_hsa(os.environ["HSA_MODE"])


def main(num_steps=40, default_mode=None):
    parser = argparse.ArgumentParser(add_help=False)
    modes = ("off", "random") if num_steps == 20 else ("off", "dynamic", "random")
    if default_mode == "step-random":
        modes = ("off", "step-random")
    parser.add_argument(
        "--hsa-mode",
        choices=modes,
        default=default_mode or ("random" if num_steps == 20 else "dynamic"),
    )
    options, remaining = parser.parse_known_args()
    os.environ["HSA_MODE"] = options.hsa_mode
    sys.argv[1:] = remaining
    install_hsa(options.hsa_mode, num_steps=num_steps)
    from sglang.cli.main import main as sglang_main

    sglang_main()


if __name__ == "__main__":
    main()

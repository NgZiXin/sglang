"""Request-scoped Wan whole-step TeaCache comparison. Keep SGLang's configured solver."""
import csv
import json
import os
from pathlib import Path

import torch

STEPS = 50


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate(stage, batch, args):
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformer3DModel

    model = stage.transformer
    if (not isinstance(model, WanTransformer3DModel) or model.hidden_size != 1536
            or len(model.blocks) != 30 or tuple(model.patch_size) != (1, 2, 2)
            or stage.transformer_2 is not None or batch.latents.shape[0] != 1):
        raise ValueError("Use one Wan2.1 T2V 1.3B video")
    if (args.num_gpus != 1 or args.enable_cfg_parallel or args.enable_torch_compile
            or args.enable_breakable_cuda_graph or args.dit_cpu_offload
            or args.dit_layerwise_offload or stage.attn_backend.get_enum() != AttentionBackendEnum.FA):
        raise ValueError("Requires single GPU, eager resident transformer and FlashAttention")
    if (batch.enable_spectrum or stage._cache_dit_requested()
            or batch.rollout or (getattr(batch, "progressive_mode", None) or "fullres") != "fullres"):
        raise ValueError("Disable other caches, rollout and progressive resolution")
    if len(batch.timesteps) != batch.num_inference_steps:
        raise ValueError("Unexpected scheduler grid")


def install():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage

    original = DenoisingStage._denoise
    if getattr(original, "_token_experiment", False):
        return

    @torch.no_grad()
    def denoise(stage, batch, server_args):
        if batch.is_warmup:
            return original(stage, batch, server_args)
        validate(stage, batch, server_args)
        folder = Path(os.environ["TOKEN_RUN"])
        if tuple(batch.latents.shape[2:]) != (21, 60, 104) or batch.num_inference_steps != STEPS:
            raise ValueError("Expected 81 frames at 480 x 832 with 50 steps")
        policy = os.environ["TOKEN_POLICY"]
        enabled = policy != "dense"
        threshold = float(policy) if enabled else None
        model = stage.transformer
        if bool(batch.enable_teacache) != enabled or not batch.do_classifier_free_guidance:
            raise ValueError("Unexpected TeaCache or CFG settings")
        if enabled:
            from sglang.multimodal_gen.configs.sample.wan import _wan_1_3b_coefficients
            from sglang.multimodal_gen.configs.sample.teacache import TeaCacheParams
            batch.teacache_params = TeaCacheParams(
                teacache_thresh=threshold, use_ret_steps=True,
                coefficients_callback=_wan_1_3b_coefficients,
                start_skipping=5, end_skipping=1.0)
            if not model._supports_cfg_cache:
                raise RuntimeError("Wan requires separate CFG caches")
            model.reset_teacache_state()

        calls = []
        decide = model.should_skip_forward_for_cached_states

        def record(**kwargs):
            negative = bool(batch.is_cfg_negative)
            if enabled:
                # The native step-zero reset checks this flag before reading the
                # current branch. Avoid resetting twice on the first CFG pair.
                model.is_cfg_negative = negative
                if model.cnt != len(calls):
                    raise RuntimeError("TeaCache counter lost CFG alignment")
            skip = decide(**kwargs)
            calls.append((negative, bool(skip)))
            return skip

        torch.cuda.reset_peak_memory_stats()
        model.should_skip_forward_for_cached_states = record
        try:
            result = original(stage, batch, server_args)
        finally:
            model.should_skip_forward_for_cached_states = decide
        peak = torch.cuda.max_memory_allocated() / 2**30
        if not torch.isfinite(result.latents).all():
            raise RuntimeError("Non-finite latents")
        rows, stats = summarize_calls(calls, threshold)
        stats.update(policy=policy, peak_allocated_gib=peak)
        write_csv(folder/"activity.csv", rows)
        (folder/"metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        print(stats, flush=True)
        return result

    denoise._token_experiment = True
    DenoisingStage._denoise = denoise


def summarize_calls(calls, threshold):
    if len(calls) != 2 * STEPS:
        raise RuntimeError("Expected 50 CFG pairs")
    rows = []
    for step, ((neg1, skip), (neg2, other)) in enumerate(zip(calls[::2], calls[1::2]), 1):
        forced = threshold is None or step <= 5
        if neg1 == neg2 or skip != other or (forced and skip):
            raise RuntimeError(f"Unexpected CFG decisions at step {step}")
        rows.append(dict(step=step, forced=int(forced), fraction=int(not skip),
                         active=0 if skip else 32760))
    full = [r["step"] for r in rows if r["fraction"]]
    return rows, dict(mode="dense" if threshold is None else "teacache",
                      threshold=threshold, steps=STEPS, full_steps=len(full),
                      active_fraction=len(full)/STEPS, refresh_steps=full)


if __name__ in ("__main__", "__mp_main__") and "TOKEN_RUN" in os.environ:
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()

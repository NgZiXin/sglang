"""Request-scoped Wan sparse experiment. Keep SGLang's configured solver."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from probe import STEPS, KVProbe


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
    if (batch.enable_teacache or batch.enable_spectrum or stage._cache_dit_requested()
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
        state = KVProbe(batch.scheduler.sigmas, batch.timesteps)
        torch.cuda.reset_peak_memory_stats()
        with state.install(stage.transformer, lambda: "uncond" if batch.is_cfg_negative else "cond"):
            result = original(stage, batch, server_args)
        peak = torch.cuda.max_memory_allocated() / 2**30
        if state.n != 32760 or not torch.isfinite(result.latents).all():
            raise RuntimeError("Invalid token count or final latents")
        scores = state.priority_maps().cpu().numpy()
        masks = state.masks()
        if not np.isfinite(scores).all():
            raise RuntimeError("Non-finite CFG priority")
        for row, mask, score in zip(state.rows, masks, scores, strict=True):
            threshold = row["threshold"]
            expected = np.ones_like(mask) if threshold is None else score > threshold
            if (mask.sum() != row["active"] or (expected & ~mask).any()
                    or (mask & ~expected).sum() != row["promoted"]):
                raise RuntimeError(f"Incorrect refresh mask at step {row['step']}")
        for key, data in (("priority", scores), ("selected", masks)):
            np.save(folder / (key + ".npy"), data.reshape(STEPS,21,30,52), allow_pickle=False)
        state.save(folder, masks, scores)
        mode = "paired_kv_probe"
        stats = dict(mode=mode, steps=STEPS, tokens=state.n, alpha=state.alpha,
                     lambda_value=state.lambda_value, peak_allocated_gib=peak, warmup=state.warmup,
                     tail=state.tail, max_age=None, active_fraction=float(masks.mean()),
                     adaptive_fraction=float(masks[state.warmup:-state.tail].mean()),
                     full_steps=int(masks.all(axis=1).sum()), empty_steps=int((~masks.any(axis=1)).sum()))
        write_csv(folder/"activity.csv", state.rows)
        summary = []
        for lo, hi in [(5,8), (9,15), (16,30), (31,42), (43,48), (5,48)]:
            part = state.rows[lo-1:hi]
            summary.append(dict(first=lo, last=hi, **{
                k: float(np.mean([r[k] for r in part]))
                for k in ("fraction", "fresh_fraction", "live_change", "fresh_change",
                          "active_dense_gap", "fresh_dense_gap", "missed_fraction",
                          "recovered_fraction", "live_priority", "fresh_priority")}))
        write_csv(folder/"summary.csv", summary)
        print("Steps 9-15", summary[1], flush=True)
        (folder/"metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        print(stats, flush=True)
        return result

    denoise._token_experiment = True
    DenoisingStage._denoise = denoise


if __name__ in ("__main__", "__mp_main__") and "TOKEN_RUN" in os.environ:
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()

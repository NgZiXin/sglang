"""Request-scoped Wan sparse experiment. Keep SGLang's configured solver."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from global_f4 import GlobalF4Cache, FRONT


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
    if getattr(original, "_f4_experiment", False):
        return

    @torch.no_grad()
    def denoise(stage, batch, server_args):
        if batch.is_warmup:
            return original(stage, batch, server_args)
        validate(stage, batch, server_args)
        folder = Path(os.environ["TOKEN_RUN"])
        mode = os.environ["TOKEN_MODE"]
        steps = batch.num_inference_steps
        n = batch.latents.shape[2] * batch.latents.shape[3] * batch.latents.shape[4] // 4
        state = None
        torch.cuda.reset_peak_memory_stats()
        if mode == "dense":
            result = original(stage, batch, server_args)
            rows = [dict(step=i+1, active=n, tokens=n, fraction=1., forced=1, padding=0)
                    for i in range(steps)]
        else:
            state = GlobalF4Cache(
                steps, float(os.environ["F4_ALPHA"]),
                sigmas=batch.scheduler.sigmas,
                grid=(batch.latents.shape[2], batch.latents.shape[3] // 2, batch.latents.shape[4] // 2),
                warmup=int(os.environ["WARMUP"]),
                tail=int(os.environ["TAIL"]),
            )
            with state.install(stage.transformer,
                               lambda: "uncond" if batch.is_cfg_negative else "cond"):
                result = original(stage, batch, server_args)
            if state.n != n:
                raise RuntimeError("Incorrect token grid")
            rows = state.rows
            counts = torch.bincount(state.refreshes, minlength=steps+1).tolist()
            write_csv(folder/"refreshes.csv", [dict(refreshes=i, tokens=v)
                                               for i, v in enumerate(counts)])
        peak = torch.cuda.max_memory_allocated() / 2**30
        latents = result.latents.detach().float().cpu().numpy()
        if not np.isfinite(latents).all():
            raise RuntimeError("Nonfinite final latents")
        ref = Path(os.environ["TOKEN_REFERENCE"])
        if mode == "dense":
            np.save(ref, latents, allow_pickle=False)
        baseline = np.load(ref, allow_pickle=False)
        if baseline.shape != latents.shape:
            raise RuntimeError("Dense and sparse latent shapes differ")
        diff = np.abs(latents - baseline)
        stats = dict(mode=mode, steps=steps, tokens=n, peak_allocated_gib=peak,
                     alpha=state.alpha if state else None,
                     saturated_steps=sum(r.get("reason") == "full" for r in rows),
                     front=FRONT, blocks=len(stage.transformer.blocks),
                     warmup=state.warmup if state else None, tail=state.tail if state else None,
                     max_age=state.max_age if state else None,
                     active_fraction=sum(r["fraction"] for r in rows)/steps,
                     full_steps=sum(r["active"] == n for r in rows),
                     empty_steps=sum(r["active"] == 0 for r in rows),
                     latent_mae=float(diff.mean()),
                     latent_rel_l1=float(diff.mean()/max(np.abs(baseline).mean(), 1e-8)))
        blocks = len(stage.transformer.blocks)
        for row in rows:
            work = (row["active"] + row["padding"]) / n
            row["block_fraction"] = (FRONT + (blocks-FRONT)*work) / blocks
        stats["block_fraction"] = sum(row["block_fraction"] for row in rows)/steps
        write_csv(folder/"activity.csv", rows)
        (folder/"metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        print(stats, flush=True)
        return result

    denoise._f4_experiment = True
    DenoisingStage._denoise = denoise


if __name__ in ("__main__", "__mp_main__") and "TOKEN_MODE" in os.environ:
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()

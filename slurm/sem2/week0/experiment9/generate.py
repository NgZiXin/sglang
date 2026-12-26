"""Request-scoped Wan sparse experiment. Keep SGLang's configured solver."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from sem_cache import SemCache


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnostics(folder, rows, ages, grid):
    import imageio.v2 as io
    steps, n = ages.shape
    if ages.min() < 0 or ages.max() >= int(os.getenv("MAX_AGE", "10")):
        raise ValueError("Invalid post-refresh age")
    for row, age in zip(rows, ages, strict=True):
        if row["active"] != int((age == 0).sum()):
            raise ValueError("Inconsistent token ages")
        row.update(mean_age=float(age.mean()), max_age=int(age.max()))
    hist = np.bincount(ages.ravel())
    write_csv(folder/"ages.csv", [dict(age=i, token_steps=int(v)) for i,v in enumerate(hist)])
    counts = (ages == 0).sum(0).reshape(grid)
    # One shared 0..steps colour scale for all latent frames and cases.
    frames, height, width = grid
    values = counts / steps
    rgb = np.stack((values, 4*values*(1-values), 1-values), axis=-1)
    cols = min(7, frames)
    sheet = np.zeros(((frames+cols-1)//cols*height, cols*width, 3), dtype=np.uint8)
    for i, tile in enumerate(rgb):
        y, x = i//cols*height, i%cols*width
        sheet[y:y+height, x:x+width] = np.rint(tile*255).astype(np.uint8)
    io.imwrite(folder/"heatmap.png", sheet.repeat(4, 0).repeat(4, 1))
    with (folder/"spatial.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "y", "x", "refreshes"])
        writer.writerows((*p, int(counts[p])) for p in np.ndindex(grid))
    return dict(mean_age=float(ages.mean()), p95_age=float(np.percentile(ages,95)),
                oldest=int(ages.max()), refresh_std=float(counts.std()),
                refresh_p10=float(np.percentile(counts,10)), refresh_p90=float(np.percentile(counts,90)))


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
        mode = os.environ["TOKEN_MODE"]
        steps = batch.num_inference_steps
        n = batch.latents.shape[2] * batch.latents.shape[3] * batch.latents.shape[4] // 4
        state = None
        torch.cuda.reset_peak_memory_stats()
        if mode == "dense":
            result = original(stage, batch, server_args)
            rows = [dict(step=i+1, active=n, tokens=n, fraction=1., forced=1, promoted=0)
                    for i in range(steps)]
        else:
            state = SemCache(mode, batch.scheduler.sigmas, steps,
                               float(os.environ["TOKEN_THRESHOLD"]),
                               interval=2, ratio=float(os.environ["MOTION_RATIO"]),
                               sm=float(os.environ["PSA_SCALE"]),
                               max_age=int(os.environ["MAX_AGE"]),
                               warmup=int(os.environ["WARMUP"]),
                               tail=int(os.environ["TAIL"]),
                               guidance=float(os.environ["TOKEN_CFG"]))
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
                     threshold=state.threshold if state and mode != "motion" else None,
                     motion_ratio=state.ratio if state and state.use_motion else None,
                     psa_scale=state.sm if state and state.use_psa else None,
                     warmup=state.warmup if state else None, tail=state.tail if state else None,
                     max_age=state.max_age if state else None,
                     active_fraction=sum(r["fraction"] for r in rows)/steps,
                     full_steps=sum(r["active"] == n for r in rows),
                     empty_steps=sum(r["active"] == 0 for r in rows),
                     latent_mae=float(diff.mean()),
                     latent_rel_l1=float(diff.mean()/max(np.abs(baseline).mean(), 1e-8)))
        grid = (batch.latents.shape[2], batch.latents.shape[3]//2, batch.latents.shape[4]//2)
        ages = torch.stack(state.ages).cpu().numpy() if state else np.zeros((steps,n), np.int16)
        stats.update(diagnostics(folder, rows, ages, grid))
        if state:
            state.report(folder, write_csv)
        frame_rates = (ages.reshape(steps, grid[0], -1) == 0).mean(-1)
        write_csv(folder/"frame_activity.csv", [
            dict(step=t+1, frame=f, fraction=float(frame_rates[t,f]))
            for t,f in np.ndindex(frame_rates.shape)])
        write_csv(folder/"activity.csv", rows)
        (folder/"metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
        print(stats, flush=True)
        return result

    denoise._token_experiment = True
    DenoisingStage._denoise = denoise


if __name__ in ("__main__", "__mp_main__") and "TOKEN_MODE" in os.environ:
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()

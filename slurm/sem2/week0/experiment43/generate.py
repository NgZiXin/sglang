"""Request-scoped Wan raw e0 sensitivity test. Keep SGLang's configured solver."""
import csv
import json
import os
from pathlib import Path

from contextlib import nullcontext

import numpy as np
import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiment4"))
from token_cache import TokenCache


class Sensitivity(TokenCache):
    def __init__(self, timesteps):
        path = Path(__file__).resolve().parents[1]/"experiment19"/"schedule.txt"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        if ([int(r["step"]) for r in rows] != list(range(1, 51)) or
                [int(r["timestep"]) for r in rows] != torch.as_tensor(timesteps).flatten().tolist()):
            raise ValueError("Expected Wan 1.3B 50-step grid, shift 8")
        self.delta = [0.] + [float(r["e0_delta"]) for r in rows[1:]]
        if not np.isfinite(self.delta).all() or min(self.delta[1:]) <= 0:
            raise ValueError("Invalid raw e0 increments")
        # Parent uses decreasing coordinates, subtracting current from previous.
        # Negative cumulative raw e0 gives exactly the positive embedding distance.
        # This only replaces the cache clock. The solver retains its own sigmas.
        super().__init__("cfg_sigma", -np.cumsum(self.delta), 50, threshold=.10,
                         warmup=5, tail=0, max_age=50, guidance=6.)
        self.selected = []

    def select(self, x):
        super().select(x)
        self.rows[-1]["e0_delta"] = self.delta[self.t]
        self.selected.append(self.ids)

    def masks(self):
        masks = torch.ones((self.steps, self.n), device=self.last.device, dtype=torch.bool)
        for row, ids in zip(masks, self.selected, strict=True):
            if ids is not None:
                row.zero_().index_fill_(0, ids, True)
        return masks.cpu().numpy()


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
        policy = os.environ["TOKEN_POLICY"]
        if policy not in ("dense", "raw_e0") or not batch.do_classifier_free_guidance:
            raise ValueError("Expected dense or raw_e0 and CFG")
        state = Sensitivity(batch.timesteps) if policy == "raw_e0" else None
        ctx = state.install(stage.transformer, lambda: "uncond" if batch.is_cfg_negative
                            else "cond") if state else nullcontext()
        torch.cuda.reset_peak_memory_stats()
        with ctx:
            result = original(stage, batch, server_args)
        peak = torch.cuda.max_memory_allocated() / 2**30
        latent = result.latents.float().cpu().numpy()
        if not np.isfinite(latent).all():
            raise RuntimeError("Non-finite final latents")
        if state is None:
            np.save(folder/"final.npy", latent)
            relative = 0.
            rows = [dict(step=i+1, forced=1, active=32760, fraction=1.) for i in range(STEPS)]
        else:
            ref = np.load(folder.parent/"dense"/"final.npy")
            relative = float(np.abs(latent-ref).sum()/np.abs(ref).sum())
            rows = state.rows
            masks = state.masks()
            if state.n != 32760 or not np.array_equal(masks.sum(1), [r["active"] for r in rows]):
                raise RuntimeError("Mask mismatch")
            np.save(folder/"selected.npy", masks.reshape(STEPS,21,30,52))
        for row in rows:
            row["decision"] = "full" if row["fraction"] == 1 else ("partial" if row["active"] else "reuse")
        stats = dict(policy=policy, steps=STEPS, token_threshold=state.threshold if state else None,
                     active_fraction=sum(r["fraction"] for r in rows)/STEPS,
                     full_steps=sum(r["decision"] == "full" for r in rows),
                     partial_steps=sum(r["decision"] == "partial" for r in rows),
                     reuse_steps=sum(r["decision"] == "reuse" for r in rows),
                     final_latent_rel=relative, peak_allocated_gib=peak)
        write_csv(folder/"activity.csv", rows)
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


"""Request-scoped Wan sparse experiment. Keep SGLang's configured solver."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

import sys
from contextlib import nullcontext
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment26"))
from time_cache import STEPS, TimeCache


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


class Ablation(TimeCache):
    reference = False

    def __init__(self, sigmas, timesteps, mode, replay):
        super().__init__(sigmas, timesteps)
        self.mode41, self.replay = mode, replay

    def select(self, x):
        super().select(x)
        if self.replay is None:
            return
        mask = self.replay[self.t].to(x.device)
        self.active = int(mask.sum())
        if self.active == 1 or (self.rows[-1]["forced"] and self.active != self.n):
            raise ValueError("Invalid replay mask")
        self.ids = None if self.active == self.n else mask.nonzero().flatten()
        self.selected[-1] = self.ids
        self.rows[-1].update(active=self.active, fraction=self.active/self.n, promoted=None)

    def wrap(self, original, first, final, branch):
        sparse = super().wrap(original, first, final, branch)

        def forward(hidden_states, *args, **kwargs):
            if self.reference:
                return original(hidden_states, *args, **kwargs)
            if self.mode41 != "perfect_kv":
                return sparse(hidden_states, *args, **kwargs)
            # B: every layer is dense. Only the final residual cache is masked.
            if first:
                self.start(hidden_states, branch(), args[2], kwargs.get("rope_cos_sin_cache"))
            out = original(hidden_states, *args, **kwargs)
            return self.merge(self.take(out)) if final else out
        return forward

    def attention(self, module, args):
        if self.reference:
            return
        if self.mode41 == "perfect_kv":
            # Track branch coverage for the parent install check. No KV is reused.
            self.kv[module, self.branch] = None
            return
        return super().attention(module, args)

    def norm_args(self, *args):
        if not self.reference:
            return super().norm_args(*args)

    def projected(self, *args):
        if not self.reference:
            return super().projected(*args)


def combine(mode, pred, ref, mask):
    # Invert Wan's unpatchify order, with one mask bit per 1x2x2 patch.
    _, _, t, h, w = ref.shape
    active = mask.view(1, 1, t, h//2, w//2).repeat_interleave(2, 3).repeat_interleave(2, 4)
    if mode == "perfect_output":
        pred = torch.where(active, pred, ref)
    err = (pred.float() - ref.float()).abs()
    row = {}
    for name, group in (("active", active), ("inactive", ~active)):
        n = int(group.sum()) * ref.size(1)
        total = float((err * group).sum())
        scale = float((ref.float().abs() * group).sum())
        row[name + "_mae"] = total/n if n else None
        row[name + "_rel"] = total/max(scale, 1e-12) if n else None
    if mode == "perfect_output" and row["inactive_mae"]:
        raise RuntimeError("Skipped outputs differ from reference")
    if mode == "perfect_kv" and row["active_mae"]:
        raise RuntimeError("Dense active outputs differ from reference")
    return pred, row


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
        mode = folder.name
        if mode not in ("dense", "original", "perfect_kv", "perfect_output"):
            raise ValueError(mode)
        if tuple(batch.latents.shape[2:]) != (21, 60, 104) or batch.num_inference_steps != STEPS:
            raise ValueError("Expected 81 frames at 480 x 832 with 50 steps")
        replay = None
        if mode.startswith("perfect"):
            masks = np.load(folder.parent/"original"/"selected.npy", allow_pickle=False)
            if masks.shape != (50, 21, 30, 52) or masks.dtype != np.bool_:
                raise ValueError("Bad masks")
            replay = torch.from_numpy(masks.reshape(STEPS, -1))
        state = None if mode == "dense" else Ablation(
            batch.scheduler.sigmas, batch.timesteps, mode, replay)
        predict = stage._predict_noise_with_cfg
        rows = []
        trajectory = np.lib.format.open_memmap(
            folder.parent/"dense"/"trajectory.npy", mode="w+" if state is None else "r",
            dtype=np.float32, shape=(STEPS+1, *batch.latents.shape))

        def latent(i, x):
            x = x.float().cpu().numpy()
            if not np.isfinite(x).all():
                raise RuntimeError("Invalid latents")
            if state is None:
                trajectory[i] = x
                return 0.
            y = trajectory[i]
            if i == 0 and not np.array_equal(x, y):
                raise RuntimeError("Different starting noise")
            return float(np.abs(x-y).sum()/max(np.abs(y).sum(), 1e-12))

        def run(**kw):
            i = len(rows)
            if kw["timestep_index"] != i or (kw.get("cfg_gate_state") or {}).get("active"):
                raise RuntimeError("Expected sequential steps with both CFG branches")
            diff = latent(i, kw["latents"])
            if i:
                rows[-1]["latent_rel"] = diff
            if state is None:
                rows.append(dict(step=i+1, active=32760))
                return predict(**kw)
            # Evaluate dense on this trajectory without reading or updating caches.
            state.reference = True
            try:
                ref = predict(**kw)
            finally:
                state.reference = False
            pred = predict(**kw)
            if state.t != i+1 or state.n != 32760:
                raise RuntimeError("Missing CFG pair or incorrect patch grid")
            mask = torch.ones(state.n, device=ref.device, dtype=torch.bool)
            if state.ids is not None:
                mask.zero_().index_fill_(0, state.ids, True)
            pred, errors = combine(mode, pred, ref, mask)
            rows.append(dict(step=i+1, active=state.active, **errors))
            return pred

        ctx = state.install(stage.transformer, lambda: "uncond" if batch.is_cfg_negative
                            else "cond") if state else nullcontext()
        with ctx, patch.object(stage, "_predict_noise_with_cfg", run):
            result = original(stage, batch, server_args)
        if len(rows) != STEPS:
            raise RuntimeError("Incomplete trajectory")
        rows[-1]["latent_rel"] = latent(STEPS, result.latents)
        trajectory.flush()
        if state:
            selected = state.masks()
            if replay is not None and not np.array_equal(selected, replay.numpy()):
                raise RuntimeError("Mask replay mismatch")
            np.save(folder/"selected.npy", selected.reshape(STEPS,21,30,52))
        write_csv(folder/"steps.csv", rows)
        stats = dict(mode=mode, final_latent_rel=rows[-1]["latent_rel"],
                     active_fraction=sum(r["active"] for r in rows)/(32760*STEPS))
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

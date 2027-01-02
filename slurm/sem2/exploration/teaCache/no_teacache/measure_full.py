"""Measure Wan 2.1 1.3B with full transformer execution on both CFG branches."""

import csv
import json
import math
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

EPS = 1e-8


def relative(current, previous, dim=None):
    old = previous.float()
    return (current.float() - old).abs().mean(dim) / old.abs().mean(dim).clamp_min(EPS)


class Recorder:
    def __init__(self, grid, steps, guidance, batch):
        self.grid = grid
        self.steps = steps
        self.guidance = float(guidance)
        self.batch = batch
        # Wan 2.1 1.3B projected-timestep polynomial from configs/sample/wan.py.
        # Only used for measurement, never for scheduling transformer execution.
        self.poly = np.poly1d([-5.21862437e04, 9.23041404e03, -5.28275948e02,
                              1.36987616e01, -4.99875664e-02])
        self.previous = {}
        self.pending = {}
        self.rows = []
        self.maps = []

    def embedding(self, module, args, result):
        self.temb, self.proj = result[:2]
        self.timestep = args[0].flatten()[0]
        self.block_index = 0

    def block(self, module, args, result):
        if self.block_index >= len(self.blocks) or module is not self.blocks[self.block_index]:
            raise RuntimeError("Unexpected Wan transformer block order")
        self.block_index += 1

    def projected(self, module, args, result):
        if self.block_index != len(self.blocks):
            raise RuntimeError(f"Only {self.block_index}/{len(self.blocks)} blocks executed")
        # Wan does not update model.is_cfg_negative when TeaCache is disabled.
        branch = "uncond" if self.batch.is_cfg_negative else "cond"
        v = result[0].detach()
        if v.ndim != 3 or v.shape[:2] != (1, math.prod(self.grid)):
            raise ValueError(f"Expected one unsharded Wan sample, got {v.shape}")
        if branch in self.pending:
            raise RuntimeError(f"Repeated {branch} before CFG pair completed")
        self.pending[branch] = v.clone()
        if len(self.pending) == 2:
            self.record()
            self.pending.clear()

    def record(self):
        cond = self.pending["cond"]
        uncond = self.pending["uncond"]
        row = dict(step=len(self.rows) + 1, timestep=float(self.timestep.item()),
                   cond_mode="full", uncond_mode="full", blocks_per_branch=self.block_index)
        current = dict(cond=cond, uncond=uncond, temb=self.temb.detach().clone(),
                       proj=self.proj.detach().clone())
        old = self.previous
        nan = float("nan")
        temb = proj = delta = polynomial = nan
        maps = np.full((5, math.prod(self.grid)), np.nan, dtype=np.float32)
        if old:
            temb = relative(current["temb"], old["temb"]).item()
            proj = relative(current["proj"], old["proj"]).item()
            polynomial = float(self.poly(proj))
            delta = max(polynomial, 0.0)
            c = relative(cond, old["cond"], -1)[0]
            u = relative(uncond, old["uncond"], -1)[0]
            # Match the normalized absolute CFG weights of experiments 11 and 12.
            wc, wu = abs(self.guidance), abs(self.guidance - 1)
            velocity = (wc * c + wu * u) / (wc + wu)
            maps[:3] = torch.stack((c, u, velocity)).cpu().numpy()
            if delta > EPS:
                maps[4] = maps[2] / (delta + EPS)
                maps[3] = np.minimum(maps[4], 1.0)
        row.update(temb_rel_l1=temb, timestep_proj_rel_l1=proj,
                   polynomial=polynomial, delta=delta,
                   velocity_mean=float(maps[2].mean()), velocity_median=float(np.median(maps[2])),
                   sensitivity_mean=float(maps[3].mean()), sensitivity_median=float(np.median(maps[3])))
        self.rows.append(row)
        self.maps.append(maps)
        self.previous = current

    def observe(self, model, stack):
        self.blocks = tuple(model.blocks)
        if not self.blocks:
            raise ValueError("No Wan transformer blocks found")
        stack.callback(model.condition_embedder.register_forward_hook(self.embedding).remove)
        for block in self.blocks:
            stack.callback(block.register_forward_hook(self.block).remove)
        stack.callback(model.proj_out.register_forward_hook(self.projected).remove)

    def save(self, out):
        if len(self.rows) != self.steps or self.pending:
            raise RuntimeError(f"Incomplete CFG pairs: {len(self.rows)}/{self.steps}")
        out.mkdir(parents=True, exist_ok=True)
        cfg = dict(latent_patch_grid=self.grid, num_inference_steps=self.steps,
                   enable_teacache=False, guidance_scale=self.guidance,
                   coefficients=self.poly.c.tolist(), eps=EPS,
                   proxy="timestep_proj",
                   velocity="normalized absolute CFG-weighted branch relative L1",
                   sensitivity="min(velocity / (max(poly(proxy_rel_l1), 0) + eps), 1.0)")
        (out / "diagnostics.json").write_text(json.dumps(cfg, indent=2))
        with (out / "diagnostics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        c, u, velocity, sensitivity, sensitivity_raw = np.stack(self.maps, axis=1)
        np.savez_compressed(out / "diagnostics.npz", cond_rel_l1=c, uncond_rel_l1=u,
                            velocity=velocity, sensitivity=sensitivity, sensitivity_raw=sensitivity_raw,
                            **{k: np.array([row[k] for row in self.rows]) for k in self.rows[0]})


def install():
    if os.environ.get("SGLANG_ENABLE_JIT_DEEPGEMM", "0") == "0":
        sys.modules.setdefault("deep_gemm", None)

    # Avoid FlashInfer RoPE JIT failing on cluster nodes without nvcc / CUDA_HOME.
    # Setting flashinfer_apply_rope_inplace = None triggers SGLang's built-in PyTorch fallback.
    import shutil

    has_cuda_toolkit = shutil.which("nvcc") is not None or os.path.isdir(
        os.environ.get("CUDA_HOME", "/usr/local/cuda")
    )
    if not has_cuda_toolkit:
        from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
            utils as rotary_utils,
        )

        rotary_utils.flashinfer_apply_rope_inplace = None

    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage

    original = DenoisingStage._denoise
    if getattr(original, "_full_diagnostics", False):
        return

    @torch.no_grad()
    def denoise(stage, batch, server_args):
        if batch.is_warmup:
            return original(stage, batch, server_args)
        if batch.enable_teacache or getattr(batch, "enable_spectrum", False):
            raise ValueError("This control requires TeaCache and Spectrum disabled")
        if not batch.do_classifier_free_guidance or server_args.enable_cfg_parallel:
            raise ValueError("This control requires sequential two-branch CFG")
        model = stage.transformer
        grid = tuple(int(n // p) for n, p in zip(batch.latents.shape[2:], model.patch_size))
        recorder = Recorder(grid, batch.num_inference_steps, batch.guidance_scale, batch)
        with ExitStack() as stack:
            recorder.observe(model, stack)
            result = original(stage, batch, server_args)
        recorder.save(Path(os.environ["WAN_DIAGNOSTICS_DIR"]))
        return result

    denoise._full_diagnostics = True
    DenoisingStage._denoise = denoise


if __name__ in ("__main__", "__mp_main__"):
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()

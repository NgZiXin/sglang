"""Record consecutive-step measurements without changing vanilla TeaCache decisions."""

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
    def __init__(self, grid, steps, guidance, params):
        self.grid = grid
        self.steps = steps
        self.guidance = float(guidance)
        self.params = params
        self.poly = np.poly1d(params.get_coefficients())
        self.previous = {}
        self.pending = {}
        self.rows = []
        self.maps = []

    def embedding(self, module, args, result):
        self.temb, self.proj = result[:2]
        self.timestep = args[0].flatten()[0]
        self.full = False

    def block(self, module, args):
        self.full = True

    def projected(self, module, args, result):
        branch = "uncond" if self.model.is_cfg_negative else "cond"
        v = result[0].detach()
        if v.ndim != 3 or v.shape[:2] != (1, math.prod(self.grid)):
            raise ValueError(f"Expected one unsharded Wan sample, got {v.shape}")
        if branch in self.pending:
            raise RuntimeError(f"Repeated {branch} before CFG pair completed")
        self.pending[branch] = (v.clone(), "full" if self.full else "cached")
        if len(self.pending) == 2:
            self.record()
            self.pending.clear()

    def record(self):
        cond, cm = self.pending["cond"]
        uncond, um = self.pending["uncond"]
        row = dict(step=len(self.rows) + 1, timestep=float(self.timestep.item()),
                   cond_mode=cm, uncond_mode=um)
        current = dict(cond=cond, uncond=uncond, temb=self.temb.detach().clone(),
                       proj=self.proj.detach().clone())
        old = self.previous
        nan = float("nan")
        temb = proj = delta = polynomial = nan
        maps = np.full((4, math.prod(self.grid)), np.nan, dtype=np.float32)
        if old:
            temb = relative(current["temb"], old["temb"]).item()
            proj = relative(current["proj"], old["proj"]).item()
            polynomial = float(self.poly(proj if self.params.use_ret_steps else temb))
            delta = max(polynomial, 0.0)
            c = relative(cond, old["cond"], -1)[0]
            u = relative(uncond, old["uncond"], -1)[0]
            # Match the normalized absolute CFG weights of experiments 11 and 12.
            wc, wu = abs(self.guidance), abs(self.guidance - 1)
            velocity = (wc * c + wu * u) / (wc + wu)
            maps[:3] = torch.stack((c, u, velocity)).cpu().numpy()
            if delta > EPS:
                maps[3] = maps[2] / (delta + EPS)
        row.update(temb_rel_l1=temb, timestep_proj_rel_l1=proj,
                   polynomial=polynomial, delta=delta,
                   velocity_mean=float(maps[2].mean()), velocity_median=float(np.median(maps[2])),
                   sensitivity_mean=float(maps[3].mean()), sensitivity_median=float(np.median(maps[3])))
        self.rows.append(row)
        self.maps.append(maps)
        self.previous = current

    def observe(self, model, stack):
        self.model = model
        for handle in (
            model.condition_embedder.register_forward_hook(self.embedding),
            model.blocks[0].register_forward_pre_hook(self.block),
            model.proj_out.register_forward_hook(self.projected),
        ):
            stack.callback(handle.remove)

    def save(self, out):
        if len(self.rows) != self.steps or self.pending:
            raise RuntimeError(f"Incomplete CFG pairs: {len(self.rows)}/{self.steps}")
        out.mkdir(parents=True, exist_ok=True)
        cfg = dict(latent_patch_grid=self.grid, num_inference_steps=self.steps,
                   tau=float(self.params.teacache_thresh), guidance_scale=self.guidance,
                   coefficients=self.poly.c.tolist(), eps=EPS,
                   proxy="timestep_proj" if self.params.use_ret_steps else "temb",
                   velocity="normalized absolute CFG-weighted branch relative L1",
                   sensitivity="velocity / (max(poly(proxy_rel_l1), 0) + eps), unclipped")
        (out / "diagnostics.json").write_text(json.dumps(cfg, indent=2))
        with (out / "diagnostics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        c, u, velocity, sensitivity = np.stack(self.maps, axis=1)
        np.savez_compressed(out / "diagnostics.npz", cond_rel_l1=c, uncond_rel_l1=u,
                            velocity=velocity, sensitivity=sensitivity,
                            **{k: np.array([row[k] for row in self.rows]) for k in self.rows[0]})


def install():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_vanilla_teacache import install as install_baseline
    install_baseline()
    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage

    original = DenoisingStage._denoise
    if getattr(original, "_vanilla_diagnostics", False):
        return

    @torch.no_grad()
    def denoise(stage, batch, server_args):
        if batch.is_warmup:
            return original(stage, batch, server_args)
        if not batch.enable_teacache or not batch.do_classifier_free_guidance:
            raise ValueError("Diagnostics require vanilla TeaCache and sequential CFG")
        params = batch.teacache_params
        if not math.isclose(params.teacache_thresh, float(os.environ["TEACACHE_THRESH"])):
            raise ValueError("Effective TeaCache threshold differs from requested threshold")
        model = stage.transformer
        grid = tuple(int(n // p) for n, p in zip(batch.latents.shape[2:], model.patch_size))
        recorder = Recorder(grid, batch.num_inference_steps, batch.guidance_scale, params)
        with ExitStack() as stack:
            recorder.observe(model, stack)
            result = original(stage, batch, server_args)
        recorder.save(Path(os.environ["TEACACHE_DIAGNOSTICS_DIR"]))
        return result

    denoise._vanilla_diagnostics = True
    DenoisingStage._denoise = denoise


if __name__ in ("__main__", "__mp_main__"):
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()

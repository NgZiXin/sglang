"""Street threshold sweep. Use Experiment 43's linear e0 policy unchanged."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiment43"))
from generate import STEPS, Sensitivity, validate, write_csv


def make_policy(timesteps, label):
    if label not in ("0.09", "0.08", "0.07"):
        raise ValueError(label)
    state = Sensitivity(timesteps)
    state.threshold = float(label)
    return state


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
        if folder.name != policy or not batch.do_classifier_free_guidance:
            raise ValueError("Expected threshold folder and CFG")
        state = make_policy(batch.timesteps, policy)
        torch.cuda.reset_peak_memory_stats()
        with state.install(stage.transformer, lambda: "uncond" if batch.is_cfg_negative else "cond"):
            result = original(stage, batch, server_args)
        peak = torch.cuda.max_memory_allocated() / 2**30
        latent = result.latents.float().cpu().numpy()
        if not np.isfinite(latent).all():
            raise RuntimeError("Non-finite final latents")
        # Retain for offline comparison if the older job has left cluster scratch.
        np.save(folder/"final.npy", latent)
        masks = state.masks()
        rows = state.rows
        if state.n != 32760 or not np.array_equal(masks.sum(1), [r["active"] for r in rows]):
            raise RuntimeError("Mask mismatch")
        np.save(folder/"selected.npy", masks.reshape(STEPS,21,30,52))
        for row in rows:
            row["decision"] = "full" if row["fraction"] == 1 else ("partial" if row["active"] else "reuse")
        stats = dict(policy=policy, steps=STEPS, token_threshold=state.threshold,
                     active_fraction=sum(r["fraction"] for r in rows)/STEPS,
                     full_steps=sum(r["decision"] == "full" for r in rows),
                     partial_steps=sum(r["decision"] == "partial" for r in rows),
                     reuse_steps=sum(r["decision"] == "reuse" for r in rows),
                     final_latent_rel=None, peak_allocated_gib=peak)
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


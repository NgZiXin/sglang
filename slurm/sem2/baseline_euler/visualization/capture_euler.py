#!/usr/bin/env python3
"""Instrument the existing baseline Euler step; run with the same SGLang CLI args.

Required env: EULER_VIZ_DIR (unique per run). Optional: EULER_VIZ_STEPS=40.
The scheduler receives the final CFG-guided flow, not a raw conditional branch.
Only one GPU, one request, batch size one are supported by this diagnostic.
"""

import json
import os
import sys
from pathlib import Path

# Explicit paths also work when multiprocessing re-executes as __mp_main__.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from euler import euler_step
from velocity_metrics import relative_change


class Recorder:
    def __init__(self):
        self.previous = None
        self.maps = []
        self.sigmas = []
        self.timesteps = []
        self.expected = int(os.environ.get("EULER_VIZ_STEPS", "40"))
        self.directory = Path(os.environ["EULER_VIZ_DIR"])
        self.directory.mkdir(parents=True, exist_ok=True)

    def record(self, model_output, scheduler, timestep):
        import numpy as np

        current = model_output.detach().float().cpu().numpy().copy()
        if current.ndim != 5 or current.shape[0] != 1:
            raise ValueError(f"Expected one Wan video [1,C,F,H,W], got {current.shape}")
        i = scheduler.step_index
        if i != len(self.maps):
            raise RuntimeError(f"Nonconsecutive scheduler step {i}; expected {len(self.maps)}")
        self.maps.append(relative_change(current, self.previous))
        self.previous = current
        self.sigmas.append(float(scheduler.sigmas[i]))
        self.timesteps.append(float(timestep))
        if len(self.maps) > self.expected:
            raise RuntimeError("More steps than EULER_VIZ_STEPS")
        if len(self.maps) == self.expected:
            meta = {
                "metric": "sum(abs(v_i-v_previous))/max(sum(abs(v_i)),1e-8)",
                "velocity": "post-CFG scheduler model_output",
                "layout": "step,batch,latent_frame,token_y,token_x",
                "latent_shape": list(current.shape),
                "patch_size": [1, 2, 2],
                "vae_temporal_stride": 4,
                "first_step": "NaN: no previous velocity",
                "steps": self.expected,
            }
            temporary = self.directory / f".velocity_change_{os.getpid()}.npz"
            np.savez_compressed(
                temporary, relative_change=np.stack(self.maps),
                sigmas=np.asarray(self.sigmas), timesteps=np.asarray(self.timesteps),
                metadata=np.asarray(json.dumps(meta)),
            )
            destination = self.directory / "velocity_change.npz"
            os.replace(temporary, destination)
            print(f"[Euler visualization] Saved {destination}", flush=True)
            self.previous = None


def recording_euler_step(scheduler, model_output, timestep, sample,
                         return_dict=True, generator=None):
    if scheduler.step_index is None:
        scheduler._init_step_index(timestep)
    if scheduler.step_index == 0:
        scheduler._velocity_visualization = Recorder()
    scheduler._velocity_visualization.record(model_output, scheduler, timestep)
    # Delegate the actual integration unchanged to the existing baseline.
    return euler_step(scheduler, model_output, timestep, sample,
                      return_dict=return_dict, generator=generator)


def install():
    if not os.environ.get("EULER_VIZ_DIR"):
        raise RuntimeError("Set EULER_VIZ_DIR to a unique output directory")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This visualization entry point supports one GPU only")
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )
    FlowUniPCMultistepScheduler.step = recording_euler_step


if __name__ in ("__main__", "__mp_main__"):
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()

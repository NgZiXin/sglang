#!/usr/bin/env python3
"""Save full post-CFG velocities while leaving the original UniPC step intact.

Run this entry point with ordinary `sglang` CLI arguments. Set VELOCITY_VIZ_DIR
to an empty/unique output directory. Supports one GPU, one video per request.
"""

import atexit
import functools
import json
import os
from pathlib import Path
import zipfile


class Recorder:
    def __init__(self, scheduler):
        import numpy as np

        self.directory = Path(os.environ["VELOCITY_VIZ_DIR"])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.destination = self.directory / "velocities.npz"
        if self.destination.exists():
            raise FileExistsError(f"Use a new output directory: {self.destination} already exists")
        self.expected = int(scheduler.num_inference_steps)
        requested = int(os.environ.get("VELOCITY_VIZ_STEPS", self.expected))
        if requested != self.expected:
            raise ValueError(f"Expected {requested} steps, scheduler has {self.expected}")
        self.partial = self.directory / f".velocities_{os.getpid()}.partial.npz"
        # No compression: stream one full tensor at a time, avoiding a second
        # whole-trajectory allocation and CPU compression during generation.
        self.archive = zipfile.ZipFile(self.partial, "x", compression=zipfile.ZIP_STORED,
                                       allowZip64=True)
        self.count = 0
        self.sigmas = []
        self.timesteps = []
        self.shape = None
        self.source_dtype = None
        self.closed = False
        atexit.register(self.close)

    def write_array(self, key, value):
        import numpy as np

        with self.archive.open(key + ".npy", "w", force_zip64=True) as stream:
            np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)

    def record(self, model_output, scheduler, timestep):
        import numpy as np

        i = scheduler.step_index
        if i != self.count or i >= self.expected:
            raise RuntimeError(f"Unexpected scheduler step {i}; expected {self.count}")
        velocity = model_output.detach().float().cpu().numpy()
        if velocity.ndim != 5 or velocity.shape[0] != 1:
            raise ValueError(f"Expected one Wan video [1,C,F,H,W], got {velocity.shape}")
        if not np.isfinite(velocity).all():
            raise ValueError(f"Non-finite velocity at step {i+1}")
        if self.shape is None:
            self.shape = list(velocity.shape)
            self.source_dtype = str(model_output.dtype)
        elif list(velocity.shape) != self.shape:
            raise ValueError("Velocity shape changed during generation")
        self.write_array(f"velocity_{i:04d}", velocity)
        self.sigmas.append(float(scheduler.sigmas[i]))
        self.timesteps.append(float(timestep))
        self.count += 1

    def finish_if_complete(self):
        import numpy as np

        if self.count != self.expected:
            return
        metadata = {
            "format_version": 1, "complete": True, "steps": self.expected,
            "velocity": "post-CFG raw model_output passed to UniPC, before scheduler conversion",
            "scheduler": "FlowUniPCMultistepScheduler (original step unchanged)",
            "storage_dtype": "float32", "source_dtype": self.source_dtype,
            "velocity_shape": self.shape, "layout": "batch,channel,latent_frame,latent_y,latent_x",
            "key_format": "velocity_{zero_based_step:04d}",
            "patch_size": [1, 2, 2], "vae_temporal_stride": 4,
        }
        self.write_array("sigmas", np.asarray(self.sigmas, dtype=np.float64))
        self.write_array("timesteps", np.asarray(self.timesteps, dtype=np.float64))
        self.write_array("metadata", np.asarray(json.dumps(metadata)))
        self.close()
        os.replace(self.partial, self.destination)
        print(f"[Velocity visualization] Saved {self.count} full velocities: {self.destination}", flush=True)

    def close(self):
        if not self.closed:
            self.archive.close()
            self.closed = True


def wrap_step(original):
    @functools.wraps(original)
    def recording_step(scheduler, model_output, timestep, sample, *args, **kwargs):
        if scheduler.step_index is None:
            scheduler._init_step_index(timestep)
        if scheduler.step_index == 0:
            old = getattr(scheduler, "_full_velocity_recorder", None)
            if old is not None:
                old.close()
            scheduler._full_velocity_recorder = Recorder(scheduler)
        recorder = scheduler._full_velocity_recorder
        recorder.record(model_output, scheduler, timestep)
        result = original(scheduler, model_output, timestep, sample, *args, **kwargs)
        # Publish only after the final original scheduler call succeeds.
        recorder.finish_if_complete()
        return result
    recording_step._full_velocity_capture = True
    return recording_step


def install():
    if not os.environ.get("VELOCITY_VIZ_DIR"):
        raise RuntimeError("Set VELOCITY_VIZ_DIR to a unique output directory")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Full velocity capture currently supports one GPU only")
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )
    if not getattr(FlowUniPCMultistepScheduler.step, "_full_velocity_capture", False):
        FlowUniPCMultistepScheduler.step = wrap_step(FlowUniPCMultistepScheduler.step)


# SGLang's spawned workers re-execute this file as __mp_main__.
if __name__ in ("__main__", "__mp_main__"):
    install()

if __name__ == "__main__":
    from sglang.cli.main import main
    main()

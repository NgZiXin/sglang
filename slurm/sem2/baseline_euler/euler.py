#!/usr/bin/env python3
"""Run the SGLang CLI with Euler integration on Wan's original sigma grid."""


def euler_step(
    scheduler, model_output, timestep, sample, return_dict=True, generator=None
):
    """Integrate the predicted flow without UniPC's predictor/corrector history."""
    if scheduler.step_index is None:
        scheduler._init_step_index(timestep)
    i = scheduler.step_index
    dt = scheduler.sigmas[i + 1] - scheduler.sigmas[i]
    prev_sample = (sample.float() + dt * model_output.float()).to(model_output.dtype)
    scheduler._step_index += 1
    if not return_dict:
        return (prev_sample,)

    from diffusers.schedulers.scheduling_utils import SchedulerOutput

    return SchedulerOutput(prev_sample=prev_sample)


def install_euler():
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    FlowUniPCMultistepScheduler.step = euler_step


# Spawned GPU workers re-execute this entry point as __mp_main__.
if __name__ in ("__main__", "__mp_main__"):
    install_euler()

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

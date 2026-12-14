"""Run 50-step A and 22-step B with scheduled transformer residual reuse."""

import argparse
import csv
import json
import time
import uuid
from pathlib import Path


# Exact subset of the baseline 50-step schedule, using zero-based indices.
from reuse_runtime import FULL_STEPS, REUSE_STEPS, installed

B_SOURCE_INDICES = tuple(range(16)) + (20, 25, 30, 35, 40, 45)
B_TIMESTEPS = (999, 997, 994, 992, 989, 986, 983, 980, 976, 973,
               969, 965, 962, 957, 953, 949, 923, 888, 842, 774, 666, 470)
TARGET_STEPS = (1, 5, 10, 15)
SOURCE_STEPS = tuple(B_SOURCE_INDICES[j] for j in TARGET_STEPS)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--prompt-a", default="A party on a sandy beach beside gentle waves, wide shot.")
    parser.add_argument("--prompt-b", default="Gentle waves roll onto an empty sandy beach, wide shot.")
    parser.add_argument("--negative-prompt", default=None,
                        help="Shared by all runs; omit to use the model default")
    parser.add_argument("--steps-a", type=int, choices=(50,), default=50,
                        help="Denoising steps for source request A")
    parser.add_argument("--steps-b", type=int, choices=(22,), default=22,
                        help="Denoising steps for the custom B schedule")
    parser.add_argument("--flow-shift", type=float, choices=(8.0,), default=8.0,
                        help="Flow shift used by both A and B")
    parser.add_argument("--wan-timestep-schedule", type=int, choices=(0,), default=0,
                        help="Wan timestep schedule used by both A and B")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the plan without loading Torch or a model")
    args = parser.parse_args(argv)
    if args.guidance_scale <= 1:
        parser.error("--guidance-scale must exceed 1 to exercise both CFG branches")
    return args


def build_schedules(config, device):
    from copy import deepcopy

    import torch
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    a = FlowUniPCMultistepScheduler(
        shift=config.flow_shift, timestep_schedule=config.wan_timestep_schedule,
    )
    a.set_timesteps(50, device=device)
    # Copy a fresh solver, then select already shifted sigma/timestep pairs.
    # Feeding these sigmas back through set_timesteps would shift them again.
    b = deepcopy(a)
    indices = list(B_SOURCE_INDICES)
    b.timesteps = a.timesteps[indices].clone()
    b.sigmas = torch.cat((a.sigmas[indices], a.sigmas[-1:]))
    b.num_inference_steps = len(indices)
    if b.timesteps.tolist() != list(B_TIMESTEPS):
        raise RuntimeError(f"Unexpected B timesteps: {b.timesteps.tolist()}")
    mapping = [
        dict(
            a_step=i + 1, b_step=j + 1,
            timestep=int(b.timesteps[j].item()),
            a_sigma=a.sigmas[i].item(), b_sigma=b.sigmas[j].item(),
            sigma_difference=abs(a.sigmas[i].item() - b.sigmas[j].item()),
        )
        for i, j in zip(SOURCE_STEPS, TARGET_STEPS)
    ]
    return a, b, mapping


def main(args):
    if args.dry_run:
        print(json.dumps(dict(
            steps_a=args.steps_a, steps_b=args.steps_b,
            b_timesteps=B_TIMESTEPS,
            full_compute_timesteps=[B_TIMESTEPS[i] for i in FULL_STEPS],
            feature_reuse_timesteps=[B_TIMESTEPS[i] for i in REUSE_STEPS],
            b_source_steps=[i + 1 for i in B_SOURCE_INDICES],
            injection_timesteps=[B_TIMESTEPS[j] for j in TARGET_STEPS],
            source_steps=[i + 1 for i in SOURCE_STEPS],
            target_steps=[j + 1 for j in TARGET_STEPS],
            block_index=0, cfg_branches=["positive", "negative"],
        ), indent=2))
        return

    import torch
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.distributed import (
        cleanup_dist_env_and_memory, get_local_torch_device,
    )
    from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
    from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
    from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_id = uuid.uuid4().hex
    settings = dict(
        height=args.height, width=args.width, num_frames=args.num_frames,
        fps=args.fps, seed=args.seed,
        guidance_scale=args.guidance_scale, progressive_mode="fullres",
        enable_cache_dit=False, enable_teacache=False, enable_spectrum=False,
        cfg_gate_step=1.0, save_output=True, output_path=str(output_dir),
    )
    if args.negative_prompt is not None:
        settings["negative_prompt"] = args.negative_prompt
    server = ServerArgs.from_kwargs(
        backend="sglang",
        model_path=args.model_path, num_gpus=1, tp_size=1,
        sp_degree=1, ulysses_degree=1, ring_degree=1,
        encoder_parallel="replicate", enable_cfg_parallel=False,
        enable_torch_compile=False, enable_breakable_cuda_graph=False,
        warmup_mode="off", attention_backend="fa",
        flow_shift=args.flow_shift,
        wan_timestep_schedule=args.wan_timestep_schedule,
    )
    set_global_server_args(server)
    rows = []
    try:
        # Execute in one worker so each request can carry its prepared scheduler.
        worker = GPUWorker(local_rank=0, rank=0, master_port=server.master_port,
                           server_args=server)

        defaults = SamplingParams.from_user_sampling_params_args(
            server.model_path, server_args=server,
            prompt=args.prompt_b, num_inference_steps=args.steps_b, **settings,
        )
        settings["negative_prompt"] = defaults.negative_prompt
        config = server.pipeline_config
        scheduler_a, scheduler_b, cache_mapping = build_schedules(
            config, get_local_torch_device(),
        )
        source_steps = list(SOURCE_STEPS)
        target_steps = list(TARGET_STEPS)
        print(f"K/V mapping (A -> B): {cache_mapping}", flush=True)
        (output_dir / "experiment.json").write_text(json.dumps(dict(
            model_path=args.model_path, prompt_a=args.prompt_a, prompt_b=args.prompt_b,
            settings=settings, cache_id=cache_id,
            cache_steps=[j + 1 for j in target_steps],
            cache_mapping=cache_mapping, cache_mapping_policy="exact_source_subset",
            timesteps_by_run={"a_full": scheduler_a.timesteps.tolist(),
                              "b_chai_kv": scheduler_b.timesteps.tolist()},
            sigmas_by_run={"a_full": scheduler_a.sigmas.tolist(),
                           "b_chai_kv": scheduler_b.sigmas.tolist()},
            steps_by_run={"a_full": args.steps_a,
                          "b_chai_kv": args.steps_b},
            block_index=0, cfg_branches=["positive", "negative"],
            cache_format="projected K after QK norm/RoPE; projected V",
            feature_reuse_policy="last_full_transformer_stack_residual_per_cfg_branch",
            full_compute_steps=[i + 1 for i in FULL_STEPS],
            feature_reuse_steps=[i + 1 for i in REUSE_STEPS],
            flow_shift=config.flow_shift,
            timestep_schedule=config.wan_timestep_schedule,
        ), indent=2), encoding="utf-8")

        for label, prompt, mode, num_steps, scheduler in (
            ("a_full", args.prompt_a, "record", args.steps_a, scheduler_a),
            ("b_chai_kv", args.prompt_b, "reuse", args.steps_b, scheduler_b),
        ):
            perf_path = output_dir / f"{label}_perf.json"
            report_path = output_dir / f"{label}_kv.json"
            # A new cache ID also prevents accepting reports from an older run.
            params = SamplingParams.from_user_sampling_params_args(
                server.model_path, server_args=server,
                **settings, prompt=prompt, num_inference_steps=num_steps,
                output_file_name=f"{label}.mp4",
                perf_dump_path=str(perf_path),
                wan_chai_kv=dict(mode=mode, cache_id=cache_id,
                                 source_steps=source_steps,
                                 target_steps=target_steps,
                                 report_path=str(report_path)),
            )
            request = prepare_request(server, params)
            request.scheduler = scheduler
            request.timesteps = scheduler.timesteps
            expected_timesteps = scheduler.timesteps.tolist()
            torch.cuda.synchronize()
            started = time.perf_counter()
            with installed(), torch.inference_mode():
                result = worker.execute_forward([request])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if result is None or getattr(result, "error", None):
                raise RuntimeError(f"Generation failed: {label}")
            if request.timesteps.tolist() != expected_timesteps:
                raise RuntimeError(f"Generation changed the requested timesteps: {label}")
            if not result.output_file_paths or any(
                not Path(p).is_file() for p in result.output_file_paths
            ):
                raise RuntimeError(f"Video export failed: {label}")
            perf = json.loads(perf_path.read_text())
            report = json.loads(report_path.read_text())
            if len(perf["denoise_steps_ms"]) != num_steps:
                raise RuntimeError(f"{label} did not execute {num_steps} denoising steps")
            expected = {
                "record": (2 * len(set(source_steps)), 0),
                "reuse": (0, 2 * len(target_steps)),
                "off": (0, 0),
            }[mode]
            if (report["cache_id"] != cache_id or report["mode"] != mode
                    or report["source_steps"] != [i + 1 for i in source_steps]
                    or report["target_steps"] != [j + 1 for j in target_steps]
                    or report["num_steps"] != num_steps
                    or report["block0_calls"] != 2 * (len(FULL_STEPS) if mode == "reuse" else num_steps)
                    or (report["captures"], report["replacements"]) != expected):
                raise RuntimeError(f"Unexpected K/V audit report: {report}")
            stages = {entry["name"]: entry["duration_ms"] for entry in perf["steps"]}
            rows.append(dict(
                label=label, actual_steps=num_steps, wall_seconds=elapsed,
                full_compute_steps=len(FULL_STEPS) if mode == "reuse" else num_steps,
                feature_reuse_steps=len(REUSE_STEPS) if mode == "reuse" else 0,
                denoising_ms=stages["DenoisingStage"],
                decoding_ms=stages["DecodingStage"],
                captures=report["captures"], replacements=report["replacements"],
                cache_bytes=report["cache_bytes"],
            ))
            with (output_dir / "summary.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(f"{label}: {num_steps} steps, {report['captures']} captures, "
                  f"{report['replacements']} replacements", flush=True)
            del result, request
    finally:
        cleanup_dist_env_and_memory()
    print(f"Outputs: {output_dir}", flush=True)


if __name__ == "__main__":
    main(parse_args())

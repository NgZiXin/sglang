"""Measure dense target Q drift inside/outside one frozen new-entity mask."""

import argparse
import csv
import json
import time
from pathlib import Path


CSV_FIELDS = [
    "step", "sigma", "layer", "branch", "reference", "reference_step",
    "reference_sigma", "sigma_gap", "mask_step", "total_tokens", "region",
    "tokens", "mean_l1", "mean_abs_reference", "relative_l1", "p95_token_relative_l1",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--prompt-a", default="a bicycle")
    parser.add_argument("--prompt-b", default="a bicycle and a car")
    parser.add_argument("--mask-entity", default="car")
    parser.add_argument("--fn", type=int, default=4, help="Main probe block; execution remains dense")
    parser.add_argument("--probe-layers", default="1,2,4", help="One-based self-attention Q probe blocks")
    parser.add_argument("--mask-step", type=int, default=2, help="Build and freeze the mask at this step")
    parser.add_argument("--probe-end-step", type=int, default=18)
    parser.add_argument("--attention-mass", type=float, default=0.90)
    parser.add_argument("--mask-layers", default="5,10,15,20,25,30")
    parser.add_argument("--mask-head-stride", type=int, default=2)
    parser.add_argument("--score-chunk", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--flow-shift", type=float, default=8.0)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        probes = [int(x) for x in args.probe_layers.split(",")]
        masks = [int(x) for x in args.mask_layers.split(",")]
    except ValueError:
        parser.error("Layer lists must be comma-separated positive integers")
    if not probes or not masks or min(probes + masks + [args.fn]) < 1:
        parser.error("Layer numbers and Fn must be positive")
    if len(set(probes)) != len(probes) or len(set(masks)) != len(masks):
        parser.error("Layer lists must not contain duplicates")
    args.probe_layers = sorted(set(probes + [args.fn]))
    args.mask_layers = [layer - 1 for layer in masks]
    if not 2 <= args.mask_step <= args.probe_end_step <= 50:
        parser.error("Require 2 <= mask step <= probe end step <= 50")
    if not 0 < args.attention_mass <= 1:
        parser.error("Attention mass must be in (0, 1]")
    if min(args.score_chunk, args.mask_head_stride, args.fps) < 1:
        parser.error("Chunk size, head stride and fps must be positive")
    if min(args.height, args.width) < 16 or args.height % 16 or args.width % 16:
        parser.error("Height and width must be positive multiples of 16")
    if args.num_frames < 1 or (args.num_frames - 1) % 4:
        parser.error("Number of frames must be 4*k+1")
    if args.guidance_scale <= 1 or args.flow_shift <= 0:
        parser.error("CFG scale must exceed 1 and flow shift must be positive")
    if not all(x.strip() for x in (args.prompt_a, args.prompt_b, args.mask_entity)):
        parser.error("Prompts and mask entity must not be empty")
    return args


def experiment_plan(args):
    return dict(
        model_path=args.model_path, prompt_a=args.prompt_a, prompt_b=args.prompt_b,
        mask_entity=args.mask_entity, fn=args.fn, probe_layers=args.probe_layers,
        fn_policy="probe_depth_only; all transformer blocks compute all tokens at every step",
        source_steps=50, target_steps=50, injection_steps=list(range(2, 17)),
        injection_block=1, injection_policy="matching_sigma_source_KV_both_CFG_branches",
        mask_step=args.mask_step, mask_policy="frozen_per_frame_cumulative_attention_mass",
        attention_mass=args.attention_mass, mask_layers=[x + 1 for x in args.mask_layers],
        mask_head_stride=args.mask_head_stride, score_chunk=args.score_chunk,
        probe_steps=list(range(args.mask_step, args.probe_end_step + 1)),
        q_location="self_attention_input_post_QK_norm_post_RoPE",
        references=["previous_target_step", f"fixed_target_step_{args.mask_step}"],
        relative_l1="mean(abs(Q_current-Q_reference)) / max(mean(abs(Q_reference)), 1e-8)",
        p95="95th percentile of per-token relative L1 over heads and head dimension",
        empty_region_metrics="blank CSV cells, not zero",
        scheduler="stock dense FlowUniPC; no regional scheduling or adaptive caching",
    )


def main(args):
    plan = experiment_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    import torch
    from q_drift_runtime import entity_token_positions, load_experiment8, make_probe_class
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.distributed import cleanup_dist_env_and_memory
    from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
    from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformerBlock
    from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

    if not torch.cuda.is_available():
        raise RuntimeError("Generation requires CUDA; --dry-run does not")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    shared = load_experiment8()
    server = ServerArgs.from_kwargs(
        model_path=args.model_path, backend="sglang", num_gpus=1, tp_size=1,
        sp_degree=1, ulysses_degree=1, ring_degree=1, encoder_parallel="replicate",
        enable_cfg_parallel=False, enable_torch_compile=False,
        enable_breakable_cuda_graph=False, warmup_mode="off", attention_backend="fa",
        flow_shift=args.flow_shift, wan_timestep_schedule=0,
    )
    set_global_server_args(server)
    experiment = None
    with (output_dir / "q_drift.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        try:
            worker = GPUWorker(local_rank=0, rank=0, master_port=server.master_port, server_args=server)
            route = worker.pipeline.get_stage("denoising_stage")
            stage = getattr(route, "standard_stage", route)
            blocks = stage.transformer.blocks
            if (stage.transformer_2 is not None or tuple(stage.transformer.patch_size) != (1, 2, 2)
                    or not all(isinstance(block, WanTransformerBlock) for block in blocks)):
                raise TypeError("Requires the single-transformer Wan2.1 T2V architecture")
            tokenizer = worker.pipeline.get_module("tokenizer")
            preprocess = server.pipeline_config.preprocess_text_funcs[0]
            target_text = preprocess(args.prompt_b) if preprocess else args.prompt_b
            positions, tokens = entity_token_positions(tokenizer, target_text, args.mask_entity)
            plan.update(entity_text_positions=positions, target_text_tokens=tokens)
            experiment = make_probe_class(shared)(output_dir, positions, args, writer, csv_file)
            experiment.install(stage)
            settings = dict(
                height=args.height, width=args.width, num_frames=args.num_frames, fps=args.fps,
                seed=args.seed, guidance_scale=args.guidance_scale, progressive_mode="fullres",
                enable_cache_dit=False, enable_teacache=False, enable_spectrum=False,
                cfg_gate_step=1.0, save_output=True, output_path=str(output_dir),
            )
            defaults = SamplingParams.from_user_sampling_params_args(
                server.model_path, server_args=server, prompt=args.prompt_b,
                num_inference_steps=50, **settings)
            settings["negative_prompt"] = defaults.negative_prompt if args.negative_prompt is None else args.negative_prompt
            plan.update(settings=settings, flow_shift=server.pipeline_config.flow_shift)
            (output_dir / "experiment.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
            for label, prompt, mode in (("a_full", args.prompt_a, "source"),
                                        ("b_chai_dense", args.prompt_b, "dense")):
                experiment.begin_run(mode)
                params = SamplingParams.from_user_sampling_params_args(
                    server.model_path, server_args=server, prompt=prompt, num_inference_steps=50,
                    output_file_name=f"{label}.mp4", perf_dump_path=str(output_dir / f"{label}_perf.json"),
                    **settings)
                request = prepare_request(server, params)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    result = worker.execute_forward([request])
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                if result is None or getattr(result, "error", None):
                    raise RuntimeError(f"Generation failed for {label}: {getattr(result, 'error', None)}")
                if not result.output_file_paths or any(not Path(p).is_file() for p in result.output_file_paths):
                    raise RuntimeError(f"Video export failed for {label}")
                report = experiment.audit(len(blocks))
                report.update(wall_seconds=elapsed, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
                (output_dir / f"{label}_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(f"{label}: {elapsed:.2f}s (instrumented diagnostic timing)", flush=True)
                del result, request
        finally:
            if experiment is not None:
                experiment.close()
            cleanup_dist_env_and_memory()
    print(f"Finished. Q drift CSV: {output_dir / 'q_drift.csv'}", flush=True)


if __name__ == "__main__":
    main(parse_args())

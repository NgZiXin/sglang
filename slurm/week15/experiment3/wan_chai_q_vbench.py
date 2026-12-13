"""Generate Wan B using first-block Q cached from request A."""

import argparse
import csv
import json
import time
import uuid
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Wan-AI/Wan2.1-T2V-14B-Diffusers")
    parser.add_argument("--prompt-a", default="A party on a sandy beach beside gentle waves, wide shot.")
    parser.add_argument("--prompt-b", default="Gentle waves roll onto an empty sandy beach, wide shot.")
    parser.add_argument("--negative-prompt", default=None,
                        help="Shared by all runs; omit to use the model default")
    parser.add_argument("--steps-a", type=int, required=True,
                        help="Denoising steps for source request A (at least 4)")
    parser.add_argument("--steps-b", type=int, required=True,
                        help="Denoising steps for cached B (at least 4)")
    parser.add_argument("--flow-shift", type=float, required=True,
                        help="Flow shift used by both A and B")
    parser.add_argument("--wan-timestep-schedule", type=int, choices=(0, 1, 2, 3), default=0,
                        help="Wan timestep schedule used by both A and B")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.steps_a < 4 or args.steps_b < 4:
        parser.error("--steps-a and --steps-b must be at least 4 for steps 2-4 reuse")
    if args.guidance_scale <= 1:
        parser.error("--guidance-scale must exceed 1 to exercise both CFG branches")
    return args


def build_cache_mapping(config, steps_a, steps_b):
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    # Construct exactly the same schedules as WanPipeline. Use sigmas rather
    # than integer timesteps, which lose precision through truncation.
    schedules = []
    for num_steps in (steps_a, steps_b):
        scheduler = FlowUniPCMultistepScheduler(
            shift=config.flow_shift, timestep_schedule=config.wan_timestep_schedule,
        )
        scheduler.set_timesteps(num_steps, device="cpu")
        schedules.append(scheduler.sigmas[:-1].tolist())
    sigmas_a, sigmas_b = schedules
    # B evaluations 2-4, excluding the terminal sigma from both schedules.
    source_steps = [
        min(range(steps_a), key=lambda i: abs(sigmas_a[i] - sigmas_b[j]))
        for j in (1, 2, 3)
    ]
    mapping = [
        dict(
            a_step=i + 1, b_step=j + 1,
            a_sigma=sigmas_a[i], b_sigma=sigmas_b[j],
            sigma_difference=abs(sigmas_a[i] - sigmas_b[j]),
        )
        for i, j in zip(source_steps, (1, 2, 3))
    ]
    return source_steps, mapping


class QueryReuse:
    """Replace only post-norm/RoPE Q, matching source steps and CFG branches."""

    def __init__(self, source_steps):
        self.source_steps = source_steps
        self.step_map = dict(zip((1, 2, 3), source_steps))
        self.cache = {}
        self.mode = 'off'
        self.calls = set()
        self.events = []

    def hook(self, module, inputs):
        from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context

        ctx = get_forward_context()
        batch = ctx.forward_batch
        if batch.is_warmup:
            return None
        step = int(ctx.current_timestep)
        negative = bool(batch.is_cfg_negative)
        call = (step, negative)
        if call in self.calls:
            raise RuntimeError(f'Duplicate first-block attention call: {call}')
        self.calls.add(call)
        q, k, v = inputs
        source_step = None
        if self.mode == 'record' and step in self.source_steps:
            source_step = step
            self.cache[call] = q.detach().clone()
        elif self.mode == 'reuse' and step in self.step_map:
            source_step = self.step_map[step]
            source = self.cache[(source_step, negative)]
            if source.shape != q.shape or source.dtype != q.dtype or source.device != q.device:
                raise RuntimeError('A/B Q shape, dtype, or device mismatch')
        if source_step is not None:
            self.events.append(dict(
                action=self.mode, step=step + 1, source_step=source_step + 1,
                block_index=0, branch='negative' if negative else 'positive',
                query_shape=list(q.shape), dtype=str(q.dtype),
            ))
            if self.mode == 'reuse':
                return (source.clone(), k, v)
        return None


def main(args):
    import torch
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.distributed import cleanup_dist_env_and_memory
    from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
    from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformerBlock
    from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_id = uuid.uuid4().hex
    server = ServerArgs.from_kwargs(
        model_path=args.model_path, backend='sglang', num_gpus=1, tp_size=1,
        sp_degree=1, ulysses_degree=1, ring_degree=1,
        encoder_parallel='replicate', enable_cfg_parallel=False,
        enable_torch_compile=False, enable_breakable_cuda_graph=False,
        warmup_mode='off', attention_backend='fa', flow_shift=args.flow_shift,
        wan_timestep_schedule=args.wan_timestep_schedule,
    )
    set_global_server_args(server)
    source_steps, cache_mapping = build_cache_mapping(
        server.pipeline_config, args.steps_a, args.steps_b,
    )
    reuse = QueryReuse(source_steps)
    handle = None
    rows = []
    try:
        worker = GPUWorker(local_rank=0, rank=0, master_port=server.master_port, server_args=server)
        route = worker.pipeline.get_stage('denoising_stage')
        stage = getattr(route, 'standard_stage', route)
        block = stage.transformer.blocks[0]
        if not isinstance(block, WanTransformerBlock):
            raise TypeError(f'Unsupported first block: {type(block)}')
        handle = block.attn1.register_forward_pre_hook(reuse.hook)
        settings = dict(
            height=args.height, width=args.width, num_frames=args.num_frames,
            fps=args.fps, seed=args.seed, guidance_scale=args.guidance_scale,
            progressive_mode='fullres', enable_cache_dit=False,
            enable_teacache=False, enable_spectrum=False, cfg_gate_step=1.0,
            save_output=True, output_path=str(output_dir),
        )
        defaults = SamplingParams.from_user_sampling_params_args(
            server.model_path, server_args=server, prompt=args.prompt_b,
            num_inference_steps=args.steps_b, **settings,
        )
        settings['negative_prompt'] = (
            defaults.negative_prompt if args.negative_prompt is None else args.negative_prompt
        )
        print(f'Q mapping (A -> B): {cache_mapping}', flush=True)
        (output_dir / 'experiment.json').write_text(json.dumps(dict(
            model_path=args.model_path, prompt_a=args.prompt_a, prompt_b=args.prompt_b,
            settings=settings, cache_id=cache_id, cache_steps=[2, 3, 4],
            cache_mapping=cache_mapping, cache_mapping_policy='nearest_sigma',
            steps_by_run={'a_full': args.steps_a, 'b_chai_q': args.steps_b},
            block_index=0, cfg_branches=['positive', 'negative'],
            cache_format='projected Q after QK norm/RoPE; K/V remain fresh',
            flow_shift=server.pipeline_config.flow_shift,
            timestep_schedule=server.pipeline_config.wan_timestep_schedule,
        ), indent=2), encoding='utf-8')
        for label, prompt, mode, num_steps in (
            ('a_full', args.prompt_a, 'record', args.steps_a),
            ('b_chai_q', args.prompt_b, 'reuse', args.steps_b),
        ):
            reuse.mode, reuse.calls, reuse.events = mode, set(), []
            perf_path = output_dir / f'{label}_perf.json'
            params = SamplingParams.from_user_sampling_params_args(
                server.model_path, server_args=server, prompt=prompt,
                num_inference_steps=num_steps, output_file_name=f'{label}.mp4',
                perf_dump_path=str(perf_path), **settings,
            )
            request = prepare_request(server, params)
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = worker.execute_forward([request])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            expected_calls = {(step, negative) for step in range(num_steps)
                              for negative in (False, True)}
            expected_cache = {(step, negative) for step in source_steps
                              for negative in (False, True)}
            expected_events = 2 * (len(set(source_steps)) if mode == 'record' else 3)
            if (reuse.calls != expected_calls or set(reuse.cache) != expected_cache
                    or len(reuse.events) != expected_events):
                raise RuntimeError(f'Unexpected Q audit for {label}')
            if result is None or getattr(result, 'error', None):
                raise RuntimeError(f'Generation failed: {label}: {getattr(result, "error", None)}')
            if not result.output_file_paths or any(not Path(p).is_file() for p in result.output_file_paths):
                raise RuntimeError(f'Video export failed: {label}')
            report = dict(
                mode=mode, cache_id=cache_id, num_steps=num_steps,
                block_index=0, block0_calls=len(reuse.calls),
                source_steps=[i + 1 for i in source_steps], target_steps=[2, 3, 4],
                captures=sum(e['action'] == 'record' for e in reuse.events),
                replacements=sum(e['action'] == 'reuse' for e in reuse.events),
                cache_bytes=sum(q.numel() * q.element_size() for q in reuse.cache.values()),
                events=reuse.events,
            )
            (output_dir / f'{label}_q.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            perf = json.loads(perf_path.read_text())
            if len(perf['denoise_steps_ms']) != num_steps:
                raise RuntimeError(f'{label} did not execute {num_steps} denoising steps')
            stages = {entry['name']: entry['duration_ms'] for entry in perf['steps']}
            rows.append(dict(
                label=label, actual_steps=num_steps, wall_seconds=elapsed,
                denoising_ms=stages['DenoisingStage'], decoding_ms=stages['DecodingStage'],
                captures=report['captures'], replacements=report['replacements'],
                cache_bytes=report['cache_bytes'],
            ))
            with (output_dir / 'summary.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(f'{label}: {num_steps} steps, {report["captures"]} captures, '
                  f'{report["replacements"]} replacements', flush=True)
            del result, request
    finally:
        if handle is not None:
            handle.remove()
        reuse.cache.clear()
        cleanup_dist_env_and_memory()
    print(f'Outputs: {output_dir}', flush=True)


if __name__ == '__main__':
    main(parse_args())

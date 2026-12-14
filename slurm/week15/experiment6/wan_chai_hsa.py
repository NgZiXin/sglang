"""Run the harp -> piano CHAI/HSA experiment in one eager worker."""

import argparse
import csv
import json
import time
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', default='Wan-AI/Wan2.1-T2V-1.3B-Diffusers')
    parser.add_argument('--steps-a', type=int, choices=(50,), default=50)
    parser.add_argument('--steps-b', type=int, choices=(50,), default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--width', type=int, default=832)
    parser.add_argument('--num-frames', type=int, default=81)
    parser.add_argument('--fps', type=int, default=16)
    parser.add_argument('--flow-shift', type=float, default=8.0)
    parser.add_argument('--guidance-scale', type=float, default=6.0)
    parser.add_argument('--negative-prompt', default=None)
    parser.add_argument('--piano-fractions', type=float, nargs=3, default=[0.75, 0.50, 0.25],
                        metavar=('PHASE1', 'PHASE2', 'PHASE3'),
                        help='Top attention fractions per latent frame for steps 3-5, 7-10, and 12-15')
    parser.add_argument('--piano-fraction', type=float, default=None,
                        help='Optional uniform override of all three --piano-fractions')
    parser.add_argument('--mask-layers', default='5,10,15,20,25,30',
                        help='One-based cross-attention layers to average')
    parser.add_argument('--mask-spatial-radius', type=int, default=0)
    parser.add_argument('--mask-temporal-radius', type=int, default=0)
    parser.add_argument('--score-chunk', type=int, default=256)
    parser.add_argument('--mask-head-stride', type=int, default=2)
    parser.add_argument('--dense-control', action='store_true',
                        help='Also generate dense 50-step B with the same CHAI injections')
    parser.add_argument('--dry-run', action='store_true', help='Print the experiment plan without loading a model')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        args.mask_layers = [int(x) - 1 for x in args.mask_layers.split(',')]
    except ValueError:
        parser.error('--mask-layers must be comma-separated one-based integers')
    if not args.mask_layers or min(args.mask_layers) < 0 or len(set(args.mask_layers)) != len(args.mask_layers):
        parser.error('--mask-layers must contain distinct positive integers')
    if args.piano_fraction is not None:
        args.piano_fractions = [args.piano_fraction] * 3
    if not all(0 < fraction <= 1 for fraction in args.piano_fractions):
        parser.error('Piano fractions must be in (0, 1]')
    if min(args.mask_spatial_radius, args.mask_temporal_radius) < 0:
        parser.error('Mask dilation radii must be nonnegative')
    if min(args.score_chunk, args.mask_head_stride, args.fps) < 1:
        parser.error('Chunk size, head stride, and fps must be positive')
    if args.height < 16 or args.width < 16 or args.height % 16 or args.width % 16:
        parser.error('Height and width must be positive multiples of 16')
    if args.num_frames < 1 or (args.num_frames - 1) % 4:
        parser.error('--num-frames must be 4*k+1')
    if args.guidance_scale <= 1 or args.flow_shift <= 0:
        parser.error('CFG scale must exceed 1 and flow shift must be positive')
    return args


def experiment_plan(args):
    full = [1, 2, 6, 11, *range(16, 51)]
    return dict(
        model_path=args.model_path, prompt_a='A person is playing harp', prompt_b='A person is playing piano',
        source_steps=50, target_steps=50, full_steps=full,
        partial_steps=[s for s in range(1, 51) if s not in full],
        injection_steps=[2, 6, 11, 16], injection_block=1,
        injection_policy='matching_sigma_source_KV_on_full_steps_only_both_CFG_branches',
        partial_attention_kv='fresh_active_and_cached_inactive_target_full_sequence',
        first_block_partial_source_injection=False,
        target_kv_cache_origin='target_projections_before_source_replacement',
        mask_refresh_steps=[2, 6, 11],
        mask_policy=('per_frame_top_fraction' if args.mask_spatial_radius == args.mask_temporal_radius == 0
                     else 'per_frame_top_fraction_then_3D_dilation'),
        piano_fractions_before_dilation=args.piano_fractions,
        mask_phases=[dict(mask_refresh_step=refresh, partial_steps=steps, fraction=fraction)
                     for refresh, steps, fraction in zip(
                         (2, 6, 11), ([3, 4, 5], [7, 8, 9, 10], [12, 13, 14, 15]), args.piano_fractions)],
        mask_spatial_radius=args.mask_spatial_radius,
        mask_temporal_radius=args.mask_temporal_radius,
        mask_layers=[i + 1 for i in args.mask_layers],
        mask_head_stride=args.mask_head_stride,
        inactive_kv='last_completed_full_target_step_at_every_layer_including_first',
        mask_entity='piano',
        inactive_latents='held_at_full_anchor_then_UniP_jump_before_next_full_evaluation',
        mask_history_policy='restart_fine_history_when_new_tokens_become_active',
        dense_control=args.dense_control,
    )


def main(args):
    plan = experiment_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    import torch
    from chai_hsa_runtime import ChaiHSAExperiment, piano_token_positions
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.distributed import cleanup_dist_env_and_memory
    from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
    from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformerBlock
    from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

    if not torch.cuda.is_available():
        raise RuntimeError('Generation requires a CUDA GPU; --dry-run does not')
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    server = ServerArgs.from_kwargs(
        model_path=args.model_path, backend='sglang', num_gpus=1, tp_size=1,
        sp_degree=1, ulysses_degree=1, ring_degree=1,
        encoder_parallel='replicate', enable_cfg_parallel=False,
        enable_torch_compile=False, enable_breakable_cuda_graph=False,
        warmup_mode='off', attention_backend='fa', flow_shift=args.flow_shift,
        wan_timestep_schedule=0,
    )
    set_global_server_args(server)
    experiment = None
    rows = []
    try:
        worker = GPUWorker(local_rank=0, rank=0, master_port=server.master_port, server_args=server)
        route = worker.pipeline.get_stage('denoising_stage')
        stage = getattr(route, 'standard_stage', route)
        blocks = stage.transformer.blocks
        if (stage.transformer_2 is not None or tuple(stage.transformer.patch_size) != (1, 2, 2)
                or not all(isinstance(block, WanTransformerBlock) for block in blocks)):
            raise TypeError('This experiment requires the single-transformer Wan2.1 T2V architecture')
        tokenizer = worker.pipeline.get_module('tokenizer')
        preprocess = server.pipeline_config.preprocess_text_funcs[0]
        target_text = preprocess(plan['prompt_b']) if preprocess else plan['prompt_b']
        positions, tokens = piano_token_positions(tokenizer, target_text)
        plan.update(piano_text_positions=positions, target_text_tokens=tokens)
        experiment = ChaiHSAExperiment(
            output_dir, positions, args.mask_layers, args.piano_fraction,
            args.mask_spatial_radius, args.mask_temporal_radius,
            args.score_chunk, args.mask_head_stride,
            piano_fractions=args.piano_fractions,
        )
        experiment.install(stage)
        settings = dict(
            height=args.height, width=args.width, num_frames=args.num_frames,
            fps=args.fps, seed=args.seed, guidance_scale=args.guidance_scale,
            progressive_mode='fullres', enable_cache_dit=False,
            enable_teacache=False, enable_spectrum=False, cfg_gate_step=1.0,
            save_output=True, output_path=str(output_dir),
        )
        defaults = SamplingParams.from_user_sampling_params_args(
            server.model_path, server_args=server, prompt=plan['prompt_b'],
            num_inference_steps=50, **settings,
        )
        settings['negative_prompt'] = defaults.negative_prompt if args.negative_prompt is None else args.negative_prompt
        plan.update(settings=settings, flow_shift=server.pipeline_config.flow_shift)
        (output_dir / 'experiment.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
        runs = [('a_full', plan['prompt_a'], 'source'),
                ('b_chai_hsa', plan['prompt_b'], 'hybrid')]
        if args.dense_control:
            runs.append(('b_chai_dense', plan['prompt_b'], 'dense'))
        for label, prompt, mode in runs:
            experiment.begin_run(mode)
            perf_path = output_dir / f'{label}_perf.json'
            params = SamplingParams.from_user_sampling_params_args(
                server.model_path, server_args=server, prompt=prompt,
                num_inference_steps=50, output_file_name=f'{label}.mp4',
                perf_dump_path=str(perf_path), **settings,
            )
            request = prepare_request(server, params)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                result = worker.execute_forward([request])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if result is None or getattr(result, 'error', None):
                raise RuntimeError(f'Generation failed for {label}: {getattr(result, "error", None)}')
            if not result.output_file_paths or any(not Path(p).is_file() for p in result.output_file_paths):
                raise RuntimeError(f'Video export failed for {label}')
            report = experiment.audit(len(blocks))
            report['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
            (output_dir / f'{label}_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            perf = json.loads(perf_path.read_text())
            if len(perf['denoise_steps_ms']) != 50:
                raise RuntimeError(f'{label} did not run all 50 global steps')
            stages = {entry['name']: entry['duration_ms'] for entry in perf['steps']}
            rows.append(dict(
                label=label, global_steps=50, wall_seconds=elapsed,
                denoising_ms=stages['DenoisingStage'], decoding_ms=stages['DecodingStage'],
                transformer_token_compute_fraction=report['transformer_token_compute_fraction'],
                source_injections=report['counts'].get('source_injections', 0),
                source_cache_bytes=report['source_cache_bytes'], target_cache_bytes=report['target_cache_bytes'],
                peak_cuda_allocated_bytes=report['peak_cuda_allocated_bytes'],
            ))
            with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(f'{label}: {elapsed:.2f}s; transformer token work '
                  f'{report["transformer_token_compute_fraction"]:.3f} of dense', flush=True)
            del result, request
    finally:
        if experiment is not None:
            experiment.close()
        cleanup_dist_env_and_memory()
    print(f'Outputs: {output_dir}', flush=True)


if __name__ == '__main__':
    main(parse_args())

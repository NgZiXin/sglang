"""Single-GPU Wan cross-request Q injection, isolated from production code.

Runs A and retains one source step's self-attention Q separately per CFG branch.
Runs B without injection (b_full), then with branch-matched Q reuse (b_q).
Q is captured/replaced after QK norm and RoPE, immediately before attention.
Both CFG branches receive their corresponding source Q; K/V remain fresh.

Inspired by https://arxiv.org/abs/2412.07750 (Sections 3-4 and Appendix A.1).
This is NOT a paper reproduction: source Q comes from an ordinary generated
trajectory, the source anchor is our choice, and we use SGLang's UniPC schedule.
Q projection still runs; any useful acceleration must come from fewer steps.
"""

import argparse
import csv
import json
import time
from pathlib import Path
from unittest.mock import patch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-path', default='Wan-AI/Wan2.1-T2V-1.3B-Diffusers')
    p.add_argument('--prompt-a', default='A horse galloping in the savanna')
    p.add_argument('--prompt-b', default='A dog running across the savanna')
    p.add_argument('--steps-a', type=int, default=50)
    p.add_argument('--steps-b', type=int, default=50)
    p.add_argument('--source-q-step', type=int, default=48)
    p.add_argument('--target-q-start', type=int, default=1)
    p.add_argument('--target-q-end', type=int, default=None)
    p.add_argument('--q-layer-start', type=int, default=20)
    p.add_argument('--q-layer-end', type=int, default=30)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--width', type=int, default=832)
    p.add_argument('--num-frames', type=int, default=81)
    p.add_argument('--fps', type=int, default=16)
    p.add_argument('--flow-shift', type=float, default=8)
    p.add_argument('--guidance-scale', type=float, default=6)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--negative-prompt', default=None)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    if a.target_q_end is None:
        a.target_q_end = max(1, a.steps_b * 3 // 5)
    if not 1 <= a.source_q_step <= a.steps_a:
        p.error('source Q step must be within the source schedule')
    if not 1 <= a.target_q_start <= a.target_q_end <= a.steps_b <= a.steps_a:
        p.error('require 1 <= target start <= target end <= steps B <= steps A')
    if not 1 <= a.q_layer_start <= a.q_layer_end:
        p.error('Q layers must be a positive inclusive range')
    if a.guidance_scale <= 1:
        p.error('guidance scale must exceed 1 for separate CFG branches')
    return a


class QueryReuse:
    def __init__(self, args):
        self.args = args
        self.cache = {}
        self.mode = 'off'
        self.events = []
        self.calls = set()

    def hook(self, layer):
        def apply(module, inputs):
            from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context

            ctx = get_forward_context()
            batch = ctx.forward_batch
            if batch.is_warmup:
                return None
            step = int(ctx.current_timestep) + 1
            negative = bool(batch.is_cfg_negative)
            call = (step, layer, negative)
            if call in self.calls:
                raise RuntimeError(f'Duplicate self-attention call: {call}')
            self.calls.add(call)
            if self.mode == 'off':
                return None
            q, k, v = inputs
            cache_key = (layer, negative)
            branch = 'negative' if negative else 'positive'
            timestep = float(batch.timesteps[step - 1].item())
            if self.mode == 'record' and step == self.args.source_q_step:
                if cache_key in self.cache:
                    raise RuntimeError(f'Duplicate Q capture at layer {layer}, branch {branch}')
                self.cache[cache_key] = q.detach().clone()
                self.events.append(dict(action='capture', step=step, layer=layer,
                                        timestep=timestep, branch=branch))
            elif self.mode == 'reuse' and self.args.target_q_start <= step <= self.args.target_q_end:
                source = self.cache[cache_key]
                if source.shape != q.shape or source.dtype != q.dtype or source.device != q.device:
                    raise RuntimeError(f'Incompatible source Q at layer {layer}')
                self.events.append(dict(action='inject', step=step, layer=layer,
                                        timestep=timestep, branch=branch,
                                        source_step=self.args.source_q_step))
                # Clone protects the cache if a backend modifies its input.
                return (source.clone(), k, v)
            return None
        return apply


def main(args):
    import torch

    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.distributed import cleanup_dist_env_and_memory
    from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
    from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import WanTransformerBlock
    from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = vars(args).copy()
    metadata['output_dir'] = str(args.output_dir.resolve())
    metadata.update(
        prompt_a_provenance='Motion by Queries Section 3 horse example',
        prompt_b_provenance='Proposed dog target for cross-species motion transfer; not a paper quote',
        cache_format='self-attention Q after norm and RoPE, held on GPU separately per CFG branch',
        cfg_branch_mapping={'positive': 'positive', 'negative': 'negative'},
        mapping='one source anchor -> configured early B steps; all step/layer numbers are one-based',
        source_extraction='ordinary A generation, not forward-noised clean video',
        scheduler='native SGLang Wan UniPC, default timestep schedule',
        interpretation='Q projection is not skipped; assess quality recovery at reduced step count',
    )
    (args.output_dir / 'experiment.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    server = ServerArgs.from_kwargs(
        model_path=args.model_path, backend='sglang', num_gpus=1, tp_size=1,
        sp_degree=1, ulysses_degree=1, ring_degree=1,
        encoder_parallel='replicate', enable_cfg_parallel=False,
        enable_torch_compile=False, enable_breakable_cuda_graph=False,
        warmup_mode='off', attention_backend='fa', flow_shift=args.flow_shift,
        wan_timestep_schedule=0,
    )
    set_global_server_args(server)
    handles = []
    reuse = QueryReuse(args)
    rows = []
    try:
        worker = GPUWorker(local_rank=0, rank=0, master_port=server.master_port, server_args=server)
        route = worker.pipeline.get_stage('denoising_stage')
        stage = getattr(route, 'standard_stage', route)
        blocks = stage.transformer.blocks
        if args.q_layer_end > len(blocks):
            raise ValueError(f'Model has {len(blocks)} layers, requested {args.q_layer_end}')
        layers = list(range(args.q_layer_start, args.q_layer_end + 1))
        for layer in layers:
            block = blocks[layer - 1]
            if not isinstance(block, WanTransformerBlock):
                raise TypeError(f'Unsupported block at layer {layer}: {type(block)}')
            handles.append(block.attn1.register_forward_pre_hook(reuse.hook(layer)))

        settings = dict(
            height=args.height, width=args.width, num_frames=args.num_frames,
            fps=args.fps, seed=args.seed, guidance_scale=args.guidance_scale,
            progressive_mode='fullres', enable_cache_dit=False,
            enable_teacache=False, enable_spectrum=False, cfg_gate_step=1.0,
            save_output=True, output_path=str(args.output_dir.resolve()),
        )
        defaults = SamplingParams.from_user_sampling_params_args(
            server.model_path, server_args=server, prompt=args.prompt_b,
            num_inference_steps=args.steps_a, **settings,
        )
        settings['negative_prompt'] = defaults.negative_prompt if args.negative_prompt is None else args.negative_prompt

        runs = [
            ('a_full', args.prompt_a, args.steps_a, 'record'),
            ('b_full', args.prompt_b, args.steps_b, 'off'),
            ('b_q', args.prompt_b, args.steps_b, 'reuse'),
        ]
        for label, prompt, steps, mode in runs:
            reuse.mode, reuse.events, reuse.calls = mode, [], set()
            params = SamplingParams.from_user_sampling_params_args(
                server.model_path, server_args=server, prompt=prompt,
                num_inference_steps=steps, output_file_name=f'{label}.mp4', **settings,
            )
            request = prepare_request(server, params)
            step_times, timesteps = [], []
            predict = stage._predict_noise_with_cfg

            def timed_predict(*, timestep_index, batch, **kwargs):
                if timestep_index != len(step_times):
                    raise RuntimeError('Unexpected denoising step order')
                timesteps.append(float(batch.timesteps[timestep_index].item()))
                torch.cuda.synchronize()
                started = time.perf_counter()
                prediction = predict(timestep_index=timestep_index, batch=batch, **kwargs)
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - started)
                return prediction

            torch.cuda.synchronize()
            started = time.perf_counter()
            with patch.object(stage, '_predict_noise_with_cfg', timed_predict):
                result = worker.pipeline.forward(request, server)
            torch.cuda.synchronize()
            pipeline_seconds = time.perf_counter() - started
            expected_calls = {(step, layer, negative) for step in range(1, steps + 1)
                              for layer in layers for negative in (False, True)}
            expected_events = 2 * len(layers) * (1 if mode == 'record' else
                              args.target_q_end - args.target_q_start + 1 if mode == 'reuse' else 0)
            expected_cache = {(layer, negative) for layer in layers for negative in (False, True)}
            if set(reuse.cache) != expected_cache:
                raise RuntimeError(f'Missing branch-specific Q cache for {label}')
            if reuse.calls != expected_calls or len(step_times) != steps or len(reuse.events) != expected_events:
                raise RuntimeError(f'Q audit failed for {label}: calls={len(reuse.calls)}, events={len(reuse.events)}')
            if result.output is None or getattr(result, 'error', None):
                raise RuntimeError(f'No video output for {label}: {getattr(result, "error", None)}')
            worker._save_output_paths(request, result)
            if not result.output_file_paths or any(not Path(p).is_file() for p in result.output_file_paths):
                raise RuntimeError(f'Video export failed for {label}')
            audit = dict(label=label, timesteps=timesteps, events=reuse.events,
                         conditional_and_negative_calls=len(reuse.calls),
                         noise_prediction_seconds=step_times, videos=result.output_file_paths)
            (args.output_dir / f'{label}_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
            rows.append(dict(label=label, steps=steps, pipeline_seconds=pipeline_seconds,
                             noise_prediction_seconds=sum(step_times), q_events=len(reuse.events),
                             cache_bytes=sum(q.numel() * q.element_size() for q in reuse.cache.values())))
            with (args.output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(json.dumps(rows[-1]), flush=True)
            del result, request
        print(f'Completed. Outputs: {[run[0] for run in runs]} in {args.output_dir}', flush=True)
    finally:
        for handle in handles:
            handle.remove()
        reuse.cache.clear()
        cleanup_dist_env_and_memory()


if __name__ == '__main__':
    main(parse_args())

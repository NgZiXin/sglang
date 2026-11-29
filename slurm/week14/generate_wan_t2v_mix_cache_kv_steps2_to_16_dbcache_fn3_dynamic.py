"""Generate Wan with block-0 K/V insertion and threshold-based DBCache F3B0 for B."""

import argparse
import csv
import json
import time
import uuid
from pathlib import Path

from sglang.multimodal_gen.runtime.pipelines_core.stages.timestep_preparation import (
    TimestepPreparationStage,
)


SOURCE_EVALUATIONS = 50
FLOW_SHIFT = 8.0

TARGET_STEPS = tuple(range(2, 17))
TARGET_INDICES = tuple(step - 1 for step in TARGET_STEPS)

EXPECTED_TIMESTEPS = [
    999, 997, 994, 992, 989, 986, 983, 980, 976, 973,
    969, 965, 962, 957, 953, 949, 944, 939, 934, 928,
    923, 916, 910, 903, 896, 888, 880, 872, 862, 852,
    842, 830, 818, 804, 790, 774, 756, 737, 716, 692,
    666, 637, 603, 565, 521, 470, 410, 337, 249, 140,
]


DB_FULL_STEPS = (2, 6, 11, 16)
DB_ELIGIBLE_REUSE_STEPS = tuple(step for step in TARGET_STEPS if step not in DB_FULL_STEPS)
DB_COMPUTE_MASK = [int(step not in DB_ELIGIBLE_REUSE_STEPS) for step in range(1, 51)]
DB_PARAMS = dict(
    Fn_compute_blocks=3, Bn_compute_blocks=0,
    max_warmup_steps=0, max_continuous_cached_steps=1,
    residual_diff_threshold=0.08,
    enable_taylorseer=False, scm_preset="none", scm_policy="dynamic",
    scm_compute_bins=[2, 1, 1, 35], scm_cache_bins=[3, 4, 4, 0],
)


def validate_dbcache_calls(audit, cache_id):
    """Accept full fallback on eligible steps and count actual reuse per branch."""
    expected_keys = {(step, branch) for step in range(1, 51)
                     for branch in ("positive", "negative")}
    if set(audit["calls"]) != expected_keys:
        raise RuntimeError("DBCache did not execute all 50 steps in both CFG branches")
    events = []
    reuse_steps = {branch: [] for branch in ("positive", "negative")}
    full_steps = {branch: [] for branch in reuse_steps}
    last_full = {branch: None for branch in reuse_steps}
    streak = {branch: 0 for branch in reuse_steps}
    for step, branch in sorted(expected_keys):
        actual = audit["calls"][(step, branch)]
        eligible = step in DB_ELIGIBLE_REUSE_STEPS
        if actual == list(range(audit["block_count"])):
            action = "full"
            source_step = None
            last_full[branch] = step
            streak[branch] = 0
            full_steps[branch].append(step)
        elif actual == list(range(DB_PARAMS["Fn_compute_blocks"])):
            if not eligible:
                raise RuntimeError(f"DBCache reused at mandatory full step {step}, {branch}")
            if last_full[branch] is None:
                raise RuntimeError("DBCache reused without a previous full computation")
            streak[branch] += 1
            if streak[branch] > DB_PARAMS["max_continuous_cached_steps"]:
                raise RuntimeError(f"DBCache exceeded consecutive reuse limit at step {step}, {branch}")
            action = "reuse"
            source_step = last_full[branch]
            reuse_steps[branch].append(step)
        else:
            raise RuntimeError(f"Unexpected blocks at step {step}, {branch}: {actual}")
        events.append(dict(step=step, branch=branch, eligible_for_reuse=eligible,
                           action=action, cached_residual_source_step=source_step,
                           executed_blocks=actual))
    return dict(cache_id=cache_id, Fn=3, Bn=0, block_count=audit["block_count"],
                policy="dynamic", residual_diff_threshold=DB_PARAMS["residual_diff_threshold"],
                max_continuous_cached_steps=DB_PARAMS["max_continuous_cached_steps"],
                compute_mask=DB_COMPUTE_MASK,
                compute_mask_meaning="1=mandatory full; 0=eligible for threshold-based reuse",
                eligible_reuse_steps=DB_ELIGIBLE_REUSE_STEPS,
                full_steps_in_window=DB_FULL_STEPS,
                full_steps_by_branch=full_steps, reuse_steps_by_branch=reuse_steps,
                full_branch_evaluations=sum(map(len, full_steps.values())),
                reuse_branch_evaluations=sum(map(len, reuse_steps.values())),
                events=events)


def install_dbcache_audit():
    """Verify actual block execution, including both CFG branches, in workers."""
    from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import DenoisingStage

    original_enable = DenoisingStage._maybe_enable_cache_dit
    original_finalize = DenoisingStage._finalize_denoising_loop

    def enable(self, num_inference_steps, batch):
        kv = getattr(batch, "wan_chai_kv", None)
        audit = None
        if not batch.is_warmup and kv and kv.get("allow_cache_dit"):
            # Save the native blocks before cache-dit wraps the ModuleList.
            blocks = list(self.transformer.blocks)
            if len(blocks) <= DB_PARAMS["Fn_compute_blocks"]:
                raise RuntimeError("DBCache requires blocks beyond the first three")
            audit = dict(block_count=len(blocks), calls={}, handles=[])
            self._week14_dbcache_audit = audit

            def make_hook(block_index):
                def hook(module, inputs, output):
                    context = get_forward_context()
                    current = context.forward_batch
                    if current.wan_chai_kv["cache_id"] != kv["cache_id"]:
                        raise RuntimeError("DBCache audit crossed request cache IDs")
                    key = (int(context.current_timestep) + 1,
                           "negative" if current.is_cfg_negative else "positive")
                    audit["calls"].setdefault(key, []).append(block_index)
                return hook

            audit["handles"] = [block.register_forward_hook(make_hook(i))
                                for i, block in enumerate(blocks)]
        try:
            return original_enable(self, num_inference_steps, batch)
        except Exception:
            if audit is not None:
                for handle in audit["handles"]:
                    handle.remove()
                del self._week14_dbcache_audit
            raise

    def finalize(self, ctx, batch, server_args):
        audit = getattr(self, "_week14_dbcache_audit", None)
        if audit is not None:
            try:
                report = validate_dbcache_calls(audit, batch.wan_chai_kv["cache_id"])
                Path(batch.wan_chai_kv["dbcache_report_path"]).write_text(
                    json.dumps(report, indent=2), encoding="utf-8")
            finally:
                for handle in audit["handles"]:
                    handle.remove()
                del self._week14_dbcache_audit
        return original_finalize(self, ctx, batch, server_args)

    DenoisingStage._maybe_enable_cache_dit = enable
    DenoisingStage._finalize_denoising_loop = finalize


# Spawned GPU workers also install these request-scoped execution audits.
install_dbcache_audit()


_original_forward = TimestepPreparationStage.forward


def prepare_experiment_timesteps(self, batch, server_args):
    # Keep the native full schedule; validate both A and B without skipping steps.
    prepared = _original_forward(self, batch, server_args)
    kv = getattr(batch, "wan_chai_kv", None)
    if not batch.is_warmup and kv and kv["mode"] in ("record", "reuse"):
        if prepared.timesteps.tolist() != EXPECTED_TIMESTEPS:
            raise RuntimeError(f"Unexpected {kv['mode']} timesteps: {prepared.timesteps.tolist()}")
    return prepared


# Spawned GPU workers import this module too, so they receive the same override.
TimestepPreparationStage.forward = prepare_experiment_timesteps


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Wan-AI/Wan2.1-T2V-14B-Diffusers")
    parser.add_argument("--prompt-a", default="A party on a sandy beach beside gentle waves, wide shot.")
    parser.add_argument("--prompt-b", default="Gentle waves roll onto an empty sandy beach, wide shot.")
    parser.add_argument("--negative-prompt", default=None,
                        help="Shared by all runs; omit to use the model default")
    parser.add_argument("--steps-a", type=int, required=True,
                        help="Denoising steps for source request A (50)")
    parser.add_argument("--steps-b", type=int, required=True,
                        help="Denoising steps for target request B (50)")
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
    if args.steps_a != SOURCE_EVALUATIONS or args.steps_b != len(EXPECTED_TIMESTEPS):
        parser.error("This experiment requires --steps-a 50 and --steps-b 50")
    if args.flow_shift != FLOW_SHIFT:
        parser.error("--flow-shift must be 8 to reproduce the requested timesteps")
    if args.wan_timestep_schedule != 0:
        parser.error("The experiment requires the default Wan scheduler mode")
    if args.guidance_scale <= 1:
        parser.error("--guidance-scale must exceed 1 to exercise both CFG branches")
    return args


def build_cache_mapping(config):
    from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
        FlowUniPCMultistepScheduler,
    )

    scheduler = FlowUniPCMultistepScheduler(
        shift=config.flow_shift, timestep_schedule=config.wan_timestep_schedule,
    )
    scheduler.set_timesteps(SOURCE_EVALUATIONS, device="cpu")
    sigmas_a = scheduler.sigmas[:-1].tolist()
    timesteps_a = scheduler.timesteps.tolist()

    scheduler.set_timesteps(SOURCE_EVALUATIONS, device="cpu")
    sigmas_b = scheduler.sigmas.tolist()
    timesteps_b = scheduler.timesteps.tolist()
    if timesteps_b != EXPECTED_TIMESTEPS or sigmas_b[-1] != 0.0:
        raise RuntimeError("The scheduler did not reproduce the requested B schedule")

    mapping = []
    for target_index in TARGET_INDICES:
        target_sigma = sigmas_b[target_index]
        target_timestep = timesteps_b[target_index]
        source_index = timesteps_a.index(target_timestep)
        source_sigma = sigmas_a[source_index]
        if source_sigma != target_sigma:
            raise RuntimeError(f"Missing exact A K/V sigma match for B timestep {target_timestep}")
        mapping.append(dict(
            a_step=source_index + 1, b_step=target_index + 1,
            a_timestep=timesteps_a[source_index], timestep=target_timestep,
            a_sigma=source_sigma, b_sigma=target_sigma,
            sigma_difference=abs(source_sigma - target_sigma),
        ))
    return mapping


def main(args):
    from cache_dit import steps_mask
    from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator

    actual_mask = steps_mask(
        compute_bins=DB_PARAMS["scm_compute_bins"],
        cache_bins=DB_PARAMS["scm_cache_bins"], total_steps=args.steps_b,
    )
    if actual_mask != DB_COMPUTE_MASK:
        raise RuntimeError(f"Cache-DiT produced an unexpected compute mask: {actual_mask}")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_id = uuid.uuid4().hex
    settings = dict(
        height=args.height, width=args.width, num_frames=args.num_frames,
        fps=args.fps, seed=args.seed, num_inference_steps=args.steps_b,
        guidance_scale=args.guidance_scale, progressive_mode="fullres",
        enable_cache_dit=False, enable_teacache=False, enable_spectrum=False,
        cfg_gate_step=1.0, save_output=True, output_path=str(output_dir),
    )
    if args.negative_prompt is not None:
        settings["negative_prompt"] = args.negative_prompt
    generator = DiffGenerator.from_pretrained(
        model_path=args.model_path, num_gpus=1, tp_size=1,
        sp_degree=1, ulysses_degree=1, ring_degree=1,
        encoder_parallel="replicate", enable_cfg_parallel=False,
        enable_torch_compile=False, enable_breakable_cuda_graph=False,
        warmup_mode="off", attention_backend="fa",
        flow_shift=args.flow_shift,
        wan_timestep_schedule=args.wan_timestep_schedule,
    )
    rows = []
    try:
        from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams

        defaults = SamplingParams.from_user_sampling_params_args(
            generator.server_args.model_path, server_args=generator.server_args,
            prompt=args.prompt_b, **settings,
        )
        settings["negative_prompt"] = defaults.negative_prompt
        config = generator.server_args.pipeline_config
        cache_mapping = build_cache_mapping(config)
        source_steps = [entry["a_step"] - 1 for entry in cache_mapping]
        print(f"K/V mapping (A -> B): {cache_mapping}", flush=True)
        (output_dir / "experiment.json").write_text(json.dumps(dict(
            model_path=args.model_path, prompt_a=args.prompt_a, prompt_b=args.prompt_b,
            settings=settings, cache_id=cache_id, cache_steps=TARGET_STEPS,
            cache_mapping=cache_mapping, cache_mapping_policy="exact_sigma",
            b_timesteps=EXPECTED_TIMESTEPS, final_sigma=0.0,
            b_initial_latent=dict(method="gaussian_noise", timestep=EXPECTED_TIMESTEPS[0]),
            b_solver_history="fresh",
            dbcache=dict(params=DB_PARAMS, compute_mask=DB_COMPUTE_MASK,
                         full_steps_in_window=DB_FULL_STEPS,
                         eligible_reuse_steps=DB_ELIGIBLE_REUSE_STEPS,
                         compute_mask_meaning="1=mandatory full; 0=eligible for threshold-based reuse",
                         scope="B only; A records without intra-cache"),
            steps_by_run={"a_full": args.steps_a,
                          "b_chai_kv": args.steps_b},
            block_index=0, cfg_branches=["positive", "negative"],
            cache_format="projected K after QK norm/RoPE; projected V",
            flow_shift=config.flow_shift,
            timestep_schedule=config.wan_timestep_schedule,
        ), indent=2), encoding="utf-8")

        for label, prompt, mode, num_steps in (
            ("a_full", args.prompt_a, "record", args.steps_a),
            ("b_chai_kv", args.prompt_b, "reuse", args.steps_b),
        ):
            perf_path = output_dir / f"{label}_perf.json"
            report_path = output_dir / f"{label}_kv.json"
            dbcache_report_path = output_dir / f"{label}_dbcache.json"
            # A new cache ID also prevents accepting reports from an older run.
            started = time.perf_counter()
            result = generator.generate(dict(
                settings, prompt=prompt, num_inference_steps=num_steps,
                enable_cache_dit=(mode == "reuse"),
                cache_dit_params=DB_PARAMS if mode == "reuse" else None,
                output_file_name=f"{label}.mp4",
                perf_dump_path=str(perf_path),
                wan_chai_kv=dict(mode=mode, cache_id=cache_id,
                                 allow_cache_dit=(mode == "reuse"),
                                 dbcache_report_path=str(dbcache_report_path),
                                 reuse_strategy="replace",
                                 target_steps=list(TARGET_INDICES),
                                 source_steps=source_steps,
                                 report_path=str(report_path)),
            ))
            elapsed = time.perf_counter() - started
            if result is None:
                raise RuntimeError(f"Generation failed: {label}")
            perf = json.loads(perf_path.read_text())
            report = json.loads(report_path.read_text())
            if len(perf["denoise_steps_ms"]) != num_steps:
                raise RuntimeError(f"{label} did not execute {num_steps} denoising steps")
            expected = {
                "record": (2 * len(set(source_steps)), 0),
                "reuse": (0, 2 * len(TARGET_INDICES)),
            }[mode]
            if (report["cache_id"] != cache_id or report["mode"] != mode
                    or report["source_steps"] != [i + 1 for i in source_steps]
                    or report["target_steps"] != list(TARGET_STEPS)
                    or report["num_steps"] != num_steps
                    or report["block0_calls"] != 2 * num_steps
                    or (report["captures"], report["replacements"]) != expected):
                raise RuntimeError(f"Unexpected K/V audit report: {report}")
            if mode == "reuse":
                db_report = json.loads(dbcache_report_path.read_text())
                if (db_report["cache_id"] != cache_id
                        or db_report["compute_mask"] != DB_COMPUTE_MASK
                        or db_report["policy"] != "dynamic"
                        or len(db_report["events"]) != 2 * num_steps
                        or (db_report["reuse_branch_evaluations"]
                            + db_report["full_branch_evaluations"]) != 2 * num_steps):
                    raise RuntimeError(f"Unexpected DBCache audit: {db_report}")
                expected_events = {
                    (target + 1, source + 1, branch)
                    for target, source in zip(TARGET_INDICES, source_steps)
                    for branch in ("positive", "negative")
                }
                actual_events = {
                    (event["step"], event["source_step"], event["branch"])
                    for event in report["events"]
                    if event["action"] == "reuse" and event["block_index"] == 0
                    and event["reuse_strategy"] == "replace"
                }
                if actual_events != expected_events:
                    raise RuntimeError(f"Unexpected K/V replacement events: {report}")
                print(f"Dynamic DBCache: {db_report['reuse_branch_evaluations']} reused, "
                      f"{db_report['full_branch_evaluations']} full branch evaluations; "
                      f"reuse by branch: {db_report['reuse_steps_by_branch']}", flush=True)
            stages = {entry["name"]: entry["duration_ms"] for entry in perf["steps"]}
            rows.append(dict(
                label=label, actual_steps=num_steps, wall_seconds=elapsed,
                denoising_ms=stages["DenoisingStage"],
                decoding_ms=stages["DecodingStage"],
                captures=report["captures"], replacements=report["replacements"],
                cache_bytes=report["cache_bytes"],
                dbcache_full_branch_evaluations=(2 * num_steps if mode == "record"
                                                else db_report["full_branch_evaluations"]),
                dbcache_reuse_branch_evaluations=(0 if mode == "record"
                                                 else db_report["reuse_branch_evaluations"]),
            ))
            with (output_dir / "summary.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            print(f"{label}: {num_steps} steps, {report['captures']} captures, "
                  f"{report['replacements']} replacements", flush=True)
            del result
    finally:
        generator.shutdown()
    print(f"Outputs: {output_dir}", flush=True)


if __name__ == "__main__":
    main(parse_args())

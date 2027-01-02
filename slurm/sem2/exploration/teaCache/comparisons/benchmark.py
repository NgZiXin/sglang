"""Launch one isolated Wan CLI process per case on the same GPU."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

TEA = Path(__file__).resolve().parents[1]
PROMPTS = {
    "horse": "a horse galloping across an open field",
    "harp": "a person playing a harp",
    "still_life": "A ceramic teapot and two cups on a wooden table in soft daylight, locked camera, still scene.",
    "lake": "A wide shot of a mountain lake at sunrise, faint ripples on the water, stationary camera.",
    "street": "A camera moving steadily down a busy city street past pedestrians and cars.",
    "surf": "A surfer racing along a breaking ocean wave, water spraying in all directions, tracking shot.",
}
THRESHOLDS = ("0.04", "0.06", "0.08")
SEED = 42
COMMON = """generate --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --num-gpus 1
--attention-backend fa --encoder-parallel replicate --enable-torch-compile false
--enable-breakable-cuda-graph false --dit-cpu-offload false --dit-layerwise-offload false
--height 480 --width 832 --num-frames 81 --fps 16 --num-inference-steps 50
--guidance-scale 6 --flow-shift 8 --save-output""".split()


def cases():
    for i, key in enumerate(PROMPTS):
        yield key, "full", ""
        # Balance which method runs first across the six prompts.
        methods = ("vanilla", "tokenwise")
        for tau in THRESHOLDS:
            for method in (methods if i % 2 == 0 else methods[::-1]):
                yield key, method, tau


def directory(root, key, method, tau):
    return root / key / (f"{method}_{tau}" if tau else method)


def command(folder, key, method, tau):
    # The baseline wrapper also provides the cluster RoPE/DeepGEMM fixes.
    # Without --enable-teacache its cache context is disabled.
    runner = TEA / "baseline/run_vanilla_teacache.py"
    env = {"SGLANG_DIFFUSION_SYNC_STAGE_PROFILING": "1", "SGLANG_ENABLE_JIT_DEEPGEMM": "0"}
    if method == "vanilla":
        env["TEACACHE_THRESH"] = tau
    elif method == "tokenwise":
        runner = TEA / "experiment15/token_teacache_runner.py"
        # Experiment 7's controller defaults match experiment 15's generate.sh.
        env.update(TOKEN_TEACACHE_DIR=str(folder), TOKEN_TEA_THRESH=tau,
                   TOKEN_TEA_CFG="6", TOKEN_TEA_SEED=str(SEED), TOKEN_TEA_PROMPT=PROMPTS[key])
    args = [sys.executable, str(runner), *COMMON, "--prompt", PROMPTS[key], "--seed", str(SEED),
            "--output-file-path", str(folder / "video.mp4"),
            "--perf-dump-path", str(folder / "perf.json")]
    if method == "vanilla":
        args.append("--enable-teacache")
    return args, env


def timing(folder):
    data = json.loads((folder / "perf.json").read_text())
    steps = data["denoise_steps_ms"]
    if [s["step"] for s in steps] != list(range(50)):
        raise ValueError(f"{folder}: expected 50 ordered denoising steps")
    ms = [float(s["duration_ms"]) for s in steps]
    if not all(math.isfinite(t) and t > 0 for t in ms):
        raise ValueError(f"{folder}: invalid denoising durations")
    return dict(denoise_s=sum(ms[1:]) / 1000, mean_step_ms=sum(ms[1:]) / 49,
                steps_11_50_s=sum(ms[10:]) / 1000, excluded_step1_ms=ms[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    inherited = {k: v for k, v in os.environ.items() if not k.startswith(("TOKEN_TEA", "TEACACHE_"))}
    for i, case in enumerate(cases(), 1):
        key, method, tau = case
        folder = directory(options.root.resolve(), *case)
        args, env = command(folder, *case)
        print(f"[{i}/42] {folder}", flush=True)
        if options.dry_run:
            print(json.dumps(dict(args=args, env=env)))
            continue
        if not Path(args[1]).is_file():
            raise FileNotFoundError(args[1])
        folder.mkdir(parents=True, exist_ok=True)
        done = folder / "complete.json"
        video = folder / "video.mp4"
        record = dict(args=args, env=env)
        if done.exists():
            if json.loads(done.read_text()) != record or not video.stat().st_size:
                raise ValueError(f"{folder}: incompatible run, use a fresh output directory")
            timing(folder)
            continue
        # Isolate stale output from interrupted runs before retrying.
        for name in ("video.mp4", "perf.json", "config.json"):
            path = folder / name
            if path.exists():
                path.replace(folder / (name + ".previous"))
        with (folder / "run.log").open("w") as log:
            print(json.dumps(record), file=log, flush=True)
            subprocess.run(args, env=inherited | env, check=True, stdout=log,
                           stderr=subprocess.STDOUT, cwd=TEA.parents[3])
        timing(folder)
        if not video.stat().st_size:
            raise ValueError(f"{folder}: empty video")
        if method == "tokenwise":
            cfg = json.loads((folder / "config.json").read_text())
            if cfg["tau"] != float(tau) or cfg["velocity_estimator"] != "accumulated_relative_l1_rolling_reference":
                raise ValueError(f"{folder}: unexpected experiment 15 settings")
        done.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

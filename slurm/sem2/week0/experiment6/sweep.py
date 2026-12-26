"""Search by observed block work only. Keep all trials for audit and fixed-threshold comparisons."""
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

WEEK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEEK / "experiment5"))
from compare import frame_errors, write

TARGET = .42
TOL = .01
CONTROL = .158489
CASES = [("f4_relative", w) for w in (2, 5, 8, 10)] + [
    ("global_relative", 2), ("cfg_sigma", 2)]
PROMPT = os.getenv("PROMPT", "a horse galloping across an open field")
SEED = int(os.getenv("SEED", "42"))


def search(run, limit=6):
    low = high = None
    threshold = CONTROL
    trials = []
    for _ in range(limit):
        row = run(threshold)
        trials.append(row)
        gap = row["block_fraction"] - TARGET
        if abs(gap) <= TOL:
            break
        if gap > 0:
            low = threshold
        else:
            high = threshold
        if low is not None and high is not None:
            threshold = math.sqrt(low * high)
        else:
            threshold *= 1.5 if gap > 0 else 1/1.5
    return min(trials, key=lambda r: abs(r["block_fraction"] - TARGET))


def launch(folder, mode, warmup, threshold, reference):
    script = WEEK / ("experiment4" if mode == "cfg_sigma" else "experiment5") / "generate.py"
    env = dict(os.environ, TOKEN_RUN=str(folder), TOKEN_MODE=mode, TOKEN_CFG="6",
               TOKEN_REFERENCE=str(reference), TOKEN_THRESHOLD=str(threshold),
               WARMUP=str(warmup), TAIL="2", MAX_AGE="10", INTERVAL="2",
               SGLANG_CACHE_DIT_ENABLED="false", SGLANG_DIFFUSION_CFG_GATE_STEP="1")
    args = [sys.executable, str(script), "generate",
            "--model-path", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "--num-gpus", "1",
            "--attention-backend", "fa", "--encoder-parallel", "replicate",
            "--enable-torch-compile", "false", "--enable-breakable-cuda-graph", "false",
            "--dit-cpu-offload", "false", "--dit-layerwise-offload", "false",
            "--prompt", PROMPT, "--seed", str(SEED), "--height", "480", "--width", "832",
            "--num-frames", "81", "--fps", "16", "--num-inference-steps", "50",
            "--guidance-scale", "6", "--flow-shift", "8", "--save-output",
            "--output-file-path", str(folder/"video.mp4"),
            "--perf-dump-path", str(folder/"perf.json")]
    with (folder/"run.log").open("w") as log:
        subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def measure(folder, mode, warmup, threshold, base):
    m = json.loads((folder/"metrics.json").read_text())
    dense = mode == "dense"
    if m["mode"] != mode or m["steps"] != 50 or m["tokens"] != 32760:
        raise ValueError(f"Unexpected model or mode in {folder}")
    if not dense and (m["warmup"], m["threshold"], m["tail"], m["max_age"]) != (warmup, threshold, 2, 10):
        raise ValueError(f"Unexpected settings in {folder}")
    perf = json.loads((folder/"perf.json").read_text())["denoise_steps_ms"]
    ms = {p["step"]+1: p["duration_ms"] for p in perf}
    if len(perf) != 50 or set(ms) != set(range(1, 51)) or any(
            not math.isfinite(t) or t <= 0 for t in ms.values()):
        raise ValueError("Invalid timings")
    with (folder/"activity.csv").open() as f:
        steps = list(csv.DictReader(f))
    if [int(s["step"]) for s in steps] != list(range(1, 51)):
        raise ValueError("Incomplete activity")
    front = 0 if mode == "cfg_sigma" else 4
    n = m["tokens"]
    for i, s in enumerate(steps, 1):
        a = int(s["active"])
        if not 0 <= a <= n or ((dense or i <= warmup or i > 48) and a != n):
            raise ValueError(f"Invalid refresh count at {i}")
        if mode == "global_relative" and a not in (0, n):
            raise ValueError("Partial global refresh")
        s["block_fraction"] = (front + (30-front)*(a+int(s.get("padding", 0)))/n)/30
        s["duration_ms"] = ms[i]
    write(folder/"steps.csv", steps)
    work = sum(s["block_fraction"] for s in steps)/50
    if not math.isclose(work, m.get("block_fraction", m["active_fraction"])):
        raise ValueError("Inconsistent block work")
    elapsed = sum(ms.values())/1000
    steady = elapsed-ms[1]/1000
    return dict(folder=folder.name, mode=mode, warmup=m["warmup"], threshold=m["threshold"],
                active_fraction=m["active_fraction"], block_fraction=work,
                gap_pp=None if dense else 100*(work-TARGET),
                matched=None if dense else abs(work-TARGET) <= TOL,
                early_active=sum(int(s["active"]) for s in steps[:10])/(10*n),
                later_active=sum(int(s["active"]) for s in steps[10:48])/(38*n),
                denoise_s=elapsed, after_first_s=steady,
                speedup=base["denoise_s"]/elapsed if base else 1.,
                speedup_after_first=base["after_first_s"]/steady if base else 1.,
                latent_rel_l1=m["latent_rel_l1"], peak_allocated_gib=m["peak_allocated_gib"])


def video_metrics(folder):
    import imageio.v2 as io
    with io.get_reader(str(folder.parent/"dense"/"video.mp4"), "ffmpeg") as ref, \
            io.get_reader(str(folder/"video.mp4"), "ffmpeg") as candidate:
        result = frame_errors(ref, candidate)
    if result["frames"] != 81:
        raise ValueError("Incomplete video")
    return result


def sweep(root, reference, generate=launch, video=video_metrics):
    (root/"prompt.txt").write_text(PROMPT+"\n")
    (root/"seed.txt").write_text(str(SEED)+"\n")
    rows, selected, controls = [], [], []
    base = None

    def trial(threshold):
        name = "dense" if mode == "dense" else f"{mode}_w{warmup}_t{threshold:.9f}"
        folder = root/name
        folder.mkdir()
        print("Running", name, flush=True)
        generate(folder, mode, warmup, threshold, reference)
        row = measure(folder, mode, warmup, threshold, base)
        row.update(video(folder) if base else dict(frames=81, rgb_mae=0., psnr_db=math.inf))
        rows.append(row)
        write(root/"trials.csv", rows)
        print(f"{name}  work {row['block_fraction']:.2%}  matched {row['matched']}", flush=True)
        return row

    mode, warmup = "dense", 2
    base = trial(0.)
    selected.append(base)
    controls.append(base)
    for mode, warmup in CASES:
        first = len(rows)
        best = search(trial)
        selected.append(best)
        controls.append(rows[first])
        write(root/"summary.csv", selected)
        write(root/"fixed_threshold.csv", controls)
        if not best["matched"]:
            print("WARNING outside target band", best["folder"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="wan_reference_") as temp:
        sweep(Path(sys.argv[1]).resolve(), Path(temp)/"dense.npy")

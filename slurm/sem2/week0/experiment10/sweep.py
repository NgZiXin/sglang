"""Search by observed block work only. Keep all trials for audit and fixed-threshold comparisons."""
import shutil
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from compare import CASES, compare, montage, write

TARGET = .40
TOL = .01
PROMPT = os.getenv("PROMPT", "a horse galloping across an open field")
SEED = int(os.getenv("SEED", "42"))


def search(run, threshold, limit=7):
    low = high = None
    trials = []
    for _ in range(limit):
        row = run(threshold)
        trials.append(row)
        gap = row["active_fraction"] - TARGET
        if abs(gap) <= TOL:
            break
        if gap > 0:
            low = (threshold, gap)
        else:
            high = (threshold, gap)
        if low is not None and high is not None:
            # Interpolate in log threshold space, staying clear of either endpoint.
            weight = min(.8, max(.2, low[1]/(low[1]-high[1])))
            threshold = math.exp((1-weight)*math.log(low[0])+weight*math.log(high[0]))
        else:
            threshold *= 2 if gap > 0 else 0.5
    return min(trials, key=lambda r: abs(r["active_fraction"] - TARGET))


def launch(folder, mode, warmup, threshold, reference):
    script = Path(__file__).with_name("generate.py")
    env = dict(os.environ, TOKEN_RUN=str(folder), TOKEN_MODE=mode, TOKEN_CFG="6",
               TOKEN_REFERENCE=str(reference), TOKEN_THRESHOLD=str(threshold),
               WARMUP=str(warmup), TAIL="2",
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


def sweep(root, reference, generate=launch):
    (root/"prompt.txt").write_text(PROMPT+"\n")
    (root/"seed.txt").write_text(str(SEED)+"\n")
    selected, trials, thresholds = {}, [], {}
    (root/"trials").mkdir()

    def run(mode, threshold, folder):
        folder.mkdir()
        print("Running", folder.name, threshold, flush=True)
        generate(folder, mode, 2, threshold, reference)
        row = json.loads((folder/"metrics.json").read_text())
        if row["mode"] != mode or row["steps"] != 50 or row["tokens"] != 32760:
            raise ValueError("Unexpected model or case")
        if mode != "dense" and (row["warmup"],row["tail"],row["max_age"],row["threshold"]) != (2,2,None,threshold):
            raise ValueError("Unexpected schedule or threshold")
        if not 0 <= row["active_fraction"] <= 1:
            raise ValueError("Invalid active fraction")
        return row

    run("dense",0.,root/"dense")
    selected["dense"] = dict(matched=None,gap_pp=None)

    for mode in CASES[1:]:
        def trial(threshold):
            folder = root/"trials"/f"{mode}_{len(trials)+1:02}"
            result = run(mode,threshold,folder)
            gap = result["active_fraction"]-TARGET
            result.update(folder=folder.name, gap_pp=100*gap, matched=abs(gap)<=TOL)
            trials.append(result)
            write(root/"trials.csv",trials)
            print(f"{mode} active {result['active_fraction']:.2%}",flush=True)
            return result

        best = search(trial,.158489)
        shutil.copytree(root/"trials"/best["folder"],root/mode)
        thresholds[mode] = best["threshold"]
        selected[mode] = {k:best[k] for k in ("folder","matched","gap_pp")}
        if not best["matched"]:
            print("WARNING outside target band",mode,flush=True)
        (root/"selected.json").write_text(json.dumps(selected,indent=2))
        (root/"thresholds.json").write_text(json.dumps(thresholds,indent=2))
    compare(root)
    montage(root)
    probe = run("probe",0.,root/"probe")
    if probe["active_fraction"] != 1.:
        raise ValueError("Signal diagnostic must run densely")
    print("Diagnostic vs dense relative latent error",probe["latent_rel_l1"],flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="wan_reference_") as tmp:
        sweep(Path(sys.argv[1]).resolve(),Path(tmp)/"dense.npy")

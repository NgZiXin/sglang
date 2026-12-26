"""Smoke test each policy once, without threshold tuning."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from compare import CASES, compare, montage

THRESHOLD = 0.158489
PROMPT = os.getenv("PROMPT", "a horse galloping across an open field")
SEED = int(os.getenv("SEED", "42"))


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
    for index, mode in enumerate(CASES, 1):
        threshold = 0. if mode == "dense" else THRESHOLD
        folder = root/mode
        print(f"[{index}/{len(CASES)}] {mode}", flush=True)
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
    compare(root)
    montage(root)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="wan_reference_") as tmp:
        sweep(Path(sys.argv[1]).resolve(),Path(tmp)/"dense.npy")

#!/bin/bash
#SBATCH --job-name=wan-hsa-frames-25-rebalance
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=wan-hsa-frames-25-rebalance-%j.out

# Usage: sbatch slurm/sem2/hsaFrames/hsa25_rebalance/run_hsa.sh
# Override the prompt with: PROMPT="a dog running happily" sbatch ...
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"

OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/hsaFrames/hsa25_rebalance"
setup_sglang_env
EXPERIMENT="$REPO_DIR/slurm/sem2/hsaFrames/hsa25_rebalance"
RUN_DIR=$(mktemp -d "$OUTPUT_DIR/run_${SLURM_JOB_ID:-manual}_XXXXXX")
mkdir -p "$RUN_DIR"/{videos,perf,logs}

PROMPT_CONFIG=$(python3 - "$EXPERIMENT/horse.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as file:
    manifest = json.load(file)
prompt, = manifest["prompts"]
print(manifest["seed"])
print(prompt["prompt_en"])
PY
)
mapfile -t PROMPT_FIELDS <<< "$PROMPT_CONFIG"
SEED="${PROMPT_FIELDS[0]}"
PROMPT="${PROMPT:-${PROMPT_FIELDS[1]}}"
cp "$EXPERIMENT/horse.json" "$RUN_DIR/horse.json"
printf '%s\n' "$PROMPT" > "$RUN_DIR/prompt.txt"

# Keep all four runs eager, dense, and resident; do not inherit cache settings.
export SGLANG_CACHE_DIT_ENABLED=false
export SGLANG_DIFFUSION_CFG_GATE_STEP=1

for MODE in off dynamic random motion; do
  python3 "$EXPERIMENT/hsa.py" generate --hsa-mode "$MODE" \
    --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --flow-shift 8 --guidance-scale 6 \
    --num-gpus 1 --encoder-parallel replicate \
    --attention-backend fa --enable-torch-compile false \
    --enable-breakable-cuda-graph false \
    --dit-cpu-offload false --dit-layerwise-offload false \
    --prompt "$PROMPT" --height 480 --width 832 \
    --num-frames 81 --fps 16 --num-inference-steps 20 --seed "$SEED" \
    --save-output --output-file-path "$RUN_DIR/videos/$MODE.mp4" \
    --perf-dump-path "$RUN_DIR/perf/$MODE.json" \
    2>&1 | tee "$RUN_DIR/logs/$MODE.log"
  test -s "$RUN_DIR/videos/$MODE.mp4"
  test -s "$RUN_DIR/perf/$MODE.json"
done

python3 - "$RUN_DIR" <<'PY'
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
baseline = None
print("\nMode       Denoising (s)  Speedup vs Euler")
for mode in ("off", "dynamic", "random", "motion"):
    perf = json.loads((root / "perf" / f"{mode}.json").read_text())
    steps = perf["denoise_steps_ms"]
    if len(steps) != 20 or {row["step"] for row in steps} != set(range(20)):
        raise ValueError(f"Expected exactly 20 measured denoising steps: {mode}")
    durations = [row["duration_ms"] for row in steps]
    if any(not math.isfinite(value) or value <= 0 for value in durations):
        raise ValueError(f"Invalid denoising timing: {mode}")
    seconds = sum(durations) / 1000
    if baseline is None:
        baseline = seconds
    print(f"{mode:10} {seconds:12.3f}  {baseline / seconds:16.3f}x")
print(f"Outputs: {root}")
PY

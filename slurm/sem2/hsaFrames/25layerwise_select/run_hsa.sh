#!/bin/bash
#SBATCH --job-name=wan-frames-25layerwise_select
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=wan-frames-25layerwise_select-%j.out

# Run ONE mode: sbatch slurm/sem2/hsaFrames/25layerwise_select/run_hsa.sh [dynamic|motion|random|off]
# Default: dynamic frame selection; motion uses layer-feature TMM; off is Euler-20.
# First/last two and every fourth middle step are full-compute: about 25% of Euler-40 token computation overall.
# Override the prompt with: PROMPT="a dog running happily" sbatch ...
set -euo pipefail
MODE="${1:-dynamic}"
if [[ $# -gt 1 || ( "$MODE" != dynamic && "$MODE" != random && "$MODE" != motion && "$MODE" != off ) ]]; then
  echo "Usage: sbatch $0 [dynamic|motion|random|off]" >&2
  exit 2
fi
source "$HOME/cp4101/sglang/slurm/common.sh"

OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/hsaFrames/25layerwise_select/recompute_per_4"
setup_sglang_env
mkdir -p "$OUTPUT_DIR"
EXPERIMENT="$REPO_DIR/slurm/sem2/hsaFrames/25layerwise_select"
RUN_DIR=$(mktemp -d "$OUTPUT_DIR/${MODE}_${SLURM_JOB_ID:-manual}_XXXXXX")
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

export SGLANG_CACHE_DIT_ENABLED=false
export SGLANG_DIFFUSION_CFG_GATE_STEP=1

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

python3 - "$RUN_DIR" "$MODE" <<'PY'
import json
import math
import sys
from pathlib import Path

root, mode = Path(sys.argv[1]), sys.argv[2]
perf = json.loads((root / "perf" / f"{mode}.json").read_text())
steps = perf["denoise_steps_ms"]
if len(steps) != 20 or {row["step"] for row in steps} != set(range(20)):
    raise ValueError("Expected exactly 20 measured denoising steps")
durations = [row["duration_ms"] for row in steps]
if any(not math.isfinite(value) or value <= 0 for value in durations):
    raise ValueError("Invalid denoising timing")
print(f"25layerwise_select mode={mode}; denoising={sum(durations) / 1000:.3f}s")
print(f"Outputs: {root}")
PY

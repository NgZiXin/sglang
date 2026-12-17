#!/bin/bash
#SBATCH --job-name=wan-hsa25-40step
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=wan-hsa25-40step-%j.out

# Generate five videos: one each for 5, 6, 7, 8, 9 total full-compute steps.
# Usage: sbatch slurm/sem2/hsa/hsa25_40step_schedule/run_hsa.sh
# PROMPT="..." may override the shared horse.json prompt.
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/hsa/hsa25_40step_schedule"
setup_sglang_env
EXPERIMENT="$REPO_DIR/slurm/sem2/hsa/hsa25_40step_schedule"
RUN_DIR=$(mktemp -d "$OUTPUT_DIR/sweep_${SLURM_JOB_ID:-manual}_XXXXXX")
mkdir -p "$RUN_DIR"/{videos,perf,logs}

PROMPT_CONFIG=$(python3 - "$EXPERIMENT/../horse.json" <<'PY'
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
cp "$EXPERIMENT/../horse.json" "$RUN_DIR/horse.json"
printf '%s\n' "$PROMPT" > "$RUN_DIR/prompt.txt"
export SGLANG_CACHE_DIT_ENABLED=false
export SGLANG_DIFFUSION_CFG_GATE_STEP=1

for FULL in 5 6 7 8 9; do
  LABEL="full_$FULL"
  python3 "$EXPERIMENT/hsa.py" generate --full-steps "$FULL" \
    --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --flow-shift 8 --guidance-scale 6 \
    --num-gpus 1 --encoder-parallel replicate \
    --attention-backend fa --enable-torch-compile false \
    --enable-breakable-cuda-graph false \
    --dit-cpu-offload false --dit-layerwise-offload false \
    --prompt "$PROMPT" --height 480 --width 832 \
    --num-frames 81 --fps 16 --num-inference-steps 40 --seed "$SEED" \
    --save-output --output-file-path "$RUN_DIR/videos/$LABEL.mp4" \
    --perf-dump-path "$RUN_DIR/perf/$LABEL.json" \
    2>&1 | tee "$RUN_DIR/logs/$LABEL.log"
  test -s "$RUN_DIR/videos/$LABEL.mp4"
  test -s "$RUN_DIR/perf/$LABEL.json"
done

python3 - "$RUN_DIR" <<'PY'
import csv
import json
import math
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
print("Full steps  Tokens per partial step  Denoising (s)  Pipeline (s)")
for full in range(5, 10):
    perf = json.loads((root / "perf" / f"full_{full}.json").read_text())
    steps = perf["denoise_steps_ms"]
    if len(steps) != 40 or {r["step"] for r in steps} != set(range(40)):
        raise ValueError(f"Expected 40 measured steps for full_{full}")
    durations = [r["duration_ms"] for r in steps]
    if any(not math.isfinite(ms) or ms <= 0 for ms in durations):
        raise ValueError(f"Invalid timing for full_{full}")
    log = (root / "logs" / f"full_{full}.log").read_text()
    match = re.search(r"fraction of 40-step reference=([0-9.]+)", log)
    if match is None:
        raise ValueError(f"Missing compute accounting for full_{full}")
    row = dict(full_steps=full, partial_token_fraction=(10-full)/(40-full),
               actual_token_compute_fraction=float(match[1]),
               denoising_s=sum(durations)/1000, pipeline_s=perf["total_duration_ms"]/1000)
    rows.append(row)
    print(f"{full:10}  {row['partial_token_fraction']:22.2%}  "
          f"{row['denoising_s']:13.3f}  {row['pipeline_s']:12.3f}")
with (root / "summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Outputs: {root}")
PY

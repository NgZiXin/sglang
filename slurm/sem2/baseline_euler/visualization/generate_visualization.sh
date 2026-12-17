#!/bin/bash
#SBATCH --job-name=wan-euler-heatmap
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=wan-euler-heatmap-%j.out

set -euo pipefail

source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="${EULER_VIZ_OUTPUT_DIR:-$SCRATCH/sglang/outputs/sem2/baseline_euler/visualization/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}}"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/baseline_euler/visualization"
# Check lightweight plotting dependencies before using GPU time.
python3 -c 'import numpy; from PIL import Image'

PROMPT_CONFIG=$(python3 - "$REPO_DIR/slurm/sem2/hsa/horse.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    config = json.load(f)
print(config["seed"])
print(config["prompts"][0]["prompt_en"])
PY
)
SEED="${PROMPT_CONFIG%%$'\n'*}"
PROMPT="${PROMPT_CONFIG#*$'\n'}"
export EULER_VIZ_DIR="$OUTPUT_DIR"
export EULER_VIZ_STEPS=40
VIDEO_PATH="$OUTPUT_DIR/wan_t2v_${SLURM_JOB_ID:-manual}.mp4"
printf '%s\n' "$PROMPT" > "$OUTPUT_DIR/prompt.txt"
printf '%s\n' "$SEED" > "$OUTPUT_DIR/seed.txt"

python3 "$SCRIPT_DIR/capture_euler.py" generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --num-gpus 1 \
  --prompt "$PROMPT" \
  --seed "$SEED" \
  --height 480 \
  --width 832 \
  --num-frames 81 \
  --fps 16 \
  --num-inference-steps 40 \
  --guidance-scale 6 \
  --flow-shift 8 \
  --save-output \
  --output-file-path "$VIDEO_PATH"

# Render heatmaps without any video decoding dependency.
python3 "$SCRIPT_DIR/plot_velocity.py" "$OUTPUT_DIR/velocity_change.npz"
echo "Video, measurements and plots: $OUTPUT_DIR"

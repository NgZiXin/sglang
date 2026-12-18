#!/bin/bash
#SBATCH --job-name=wan-t2v
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:50:00
#SBATCH --output=wan-t2v-%j.out

set -euo pipefail

source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/baseline/baseline_50steps"
setup_sglang_env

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

sglang generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --num-gpus 1 \
  --prompt "$PROMPT" \
  --seed "$SEED" \
  --height 480 \
  --width 832 \
  --num-frames 81 \
  --fps 16 \
  --num-inference-steps 50 \
  --guidance-scale 6 \
  --flow-shift 8 \
  --save-output \
  --output-file-path "$OUTPUT_DIR/wan_t2v_${SLURM_JOB_ID:-manual}.mp4"

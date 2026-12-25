#!/bin/bash
#SBATCH --job-name=wan-intervals
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=wan-intervals-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment1/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment1"
if [[ -e "$OUTPUT_DIR/prompt.txt" || -e "$OUTPUT_DIR/analysis" ]]; then exit 1; fi
export INTERVAL_STEPS=50 INTERVAL_CFG=6 INTERVAL_DIR="$OUTPUT_DIR"
echo "Writing first-crossing measurements to $INTERVAL_DIR"
config=$(python3 - "$SCRIPT_DIR/horse.json" "${PROMPT_INDEX:-0}" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    config = json.load(f)
print(config["seed"])
print(config["prompts"][int(sys.argv[2])]["prompt_en"])
PY
)
seed="${SEED:-${config%%$'\n'*}}"
prompt="${PROMPT:-${config#*$'\n'}}"
printf '%s\n' "$prompt" > "$INTERVAL_DIR/prompt.txt"
printf '%s\n' "$seed" > "$INTERVAL_DIR/seed.txt"
python3 "$SCRIPT_DIR/capture.py" generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --num-gpus 1 \
  --prompt "$prompt" --seed "$seed" --height 480 --width 832 \
  --num-frames 81 --fps 16 --num-inference-steps "$INTERVAL_STEPS" \
  --guidance-scale "$INTERVAL_CFG" --flow-shift 8 --save-output \
  --output-file-path "$INTERVAL_DIR/dense.mp4"
test -s "$INTERVAL_DIR/analysis/summary.csv"

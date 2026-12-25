#!/bin/bash
#SBATCH --job-name=wan-history
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:50:00
#SBATCH --output=wan-history-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/exploration/token_teaCache/historical/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/exploration/token_teaCache/historical"
if [[ -e "$OUTPUT_DIR/step_002_lag_1.npz" ]]; then exit 1; fi
export TOKEN_DIR="$OUTPUT_DIR" TOKEN_CFG=6
echo "Writing token measurements to $TOKEN_DIR"
config=$(python3 - "$REPO_DIR/slurm/sem2/hsa/horse.json" "${PROMPT_INDEX:-0}" <<'PY'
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
printf '%s\n' "$prompt" > "$TOKEN_DIR/prompt.txt"
printf '%s\n' "$seed" > "$TOKEN_DIR/seed.txt"
python3 "$SCRIPT_DIR/capture_history.py" generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --num-gpus 1 \
  --prompt "$prompt" --seed "$seed" --height 480 --width 832 \
  --num-frames 81 --fps 16 --num-inference-steps 50 \
  --guidance-scale "$TOKEN_CFG" --flow-shift 8 --save-output \
  --output-file-path "$TOKEN_DIR/dense.mp4"
python3 "$SCRIPT_DIR/history.py" "$TOKEN_DIR" --lags {1..10} --gaps 1 4 8 --require-abs

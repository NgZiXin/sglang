#!/bin/bash
#SBATCH --job-name=wan-token-db
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=wan-token-db-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/exploration/token_dbcache/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/exploration/token_dbcache"
if [[ -e "$OUTPUT_DIR/back.txt" || -e "$OUTPUT_DIR/analysis" ]]; then exit 1; fi
# export DB_SAVE_NPZ=1  # Optional raw maps for offline reanalysis.
export DB_STEPS=50
export DB_DIR="$OUTPUT_DIR" DB_CFG=6 DB_BACK="${BACK:-0}"
echo "Back blocks: $DB_BACK"
printf '%s\n' "$DB_BACK" > "$DB_DIR/back.txt"
echo "Writing token measurements to $DB_DIR"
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
printf '%s\n' "$prompt" > "$DB_DIR/prompt.txt"
printf '%s\n' "$seed" > "$DB_DIR/seed.txt"
python3 "$SCRIPT_DIR/capture.py" generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --num-gpus 1 \
  --prompt "$prompt" --seed "$seed" --height 480 --width 832 \
  --num-frames 81 --fps 16 --num-inference-steps "$DB_STEPS" \
  --guidance-scale "$DB_CFG" --flow-shift 8 --save-output \
  --output-file-path "$DB_DIR/dense.mp4"
test -s "$DB_DIR/analysis/overall.csv"

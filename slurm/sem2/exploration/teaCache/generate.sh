#!/bin/bash
#SBATCH --job-name=wan-token-teacache
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:50:00
#SBATCH --output=wan-token-teacache-%j.out
set -euo pipefail

source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/exploration/teaCache/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/exploration/teaCache"

# Match sem2/hsa/horse.json & sem2/exploration/token_teaCache defaults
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
cfg="${CFG:-6}"

# Token-wise TeaCache hyperparameters (override via env when submitting)
export TOKEN_TEACACHE_DIR="$OUTPUT_DIR"
export TOKEN_TEA_CFG="$cfg"
export TOKEN_TEA_SEED="$seed"
export TOKEN_TEA_PROMPT="$prompt"
export TOKEN_TEA_WARMUP_STEPS="${WARMUP_STEPS:-10}"
export TOKEN_TEA_SENS_START_STEP="${SENS_START_STEP:-2}"
export TOKEN_TEA_THRESH="${TEA_THRESH:-0.08}"
export TOKEN_TEA_S_MIN="${S_MIN:-0.001}"
export TOKEN_TEA_S_MAX="${S_MAX:-1.0}"
export TOKEN_TEA_USE_RET_STEPS="${USE_RET_STEPS:-true}"
export TOKEN_TEA_START_SKIPPING="${START_SKIPPING:-5}"
export TOKEN_TEA_FULL_FALLBACK_FRAC="${FULL_FALLBACK_FRAC:-1.0}"

mkdir -p "$OUTPUT_DIR"
printf '%s\n' "$prompt" > "$OUTPUT_DIR/prompt.txt"
printf '%s\n' "$seed" > "$OUTPUT_DIR/seed.txt"

echo "Writing Token-Wise TeaCache outputs to $OUTPUT_DIR"
echo "prompt=$prompt | seed=$seed | cfg=$cfg | thresh=$TOKEN_TEA_THRESH | warmup=$TOKEN_TEA_WARMUP_STEPS | sens_start=$TOKEN_TEA_SENS_START_STEP | s=[$TOKEN_TEA_S_MIN, $TOKEN_TEA_S_MAX]"

python3 "$SCRIPT_DIR/token_teacache_runner.py" generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --num-gpus 1 \
  --prompt "$prompt" --seed "$seed" --height 480 --width 832 \
  --num-frames 81 --fps 16 --num-inference-steps 50 \
  --guidance-scale "$cfg" --flow-shift 8 --save-output \
  --output-file-path "$OUTPUT_DIR/token_teacache.mp4"

echo "Done. Results in $OUTPUT_DIR"
ls -lh "$OUTPUT_DIR"

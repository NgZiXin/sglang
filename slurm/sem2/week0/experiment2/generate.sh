#!/bin/bash
#SBATCH --job-name=wan-timing
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=wan-timing-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment2/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment2"
if [[ -e "$OUTPUT_DIR/runs.txt" ]]; then echo "Existing run" >&2; exit 1; fi
export TIMING_STEPS=50 TIMING_CFG=6 TIMING_DIR="$OUTPUT_DIR"
prompt="${PROMPT:-a horse galloping across an open field}"
seed="${SEED:-42}"
echo "Writing raw-signal results to $OUTPUT_DIR"
printf '%s\t%s\n' "$seed" "$prompt" > "$OUTPUT_DIR/runs.txt"
python3 "$SCRIPT_DIR/capture.py" generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --num-gpus 1 \
  --prompt "$prompt" --seed "$seed" --height 480 --width 832 \
  --num-frames 81 --fps 16 --num-inference-steps "$TIMING_STEPS" \
  --guidance-scale "$TIMING_CFG" --flow-shift 8 --save-output \
  --output-file-path "$OUTPUT_DIR/dense.mp4"
test -s "$OUTPUT_DIR/timing.csv"

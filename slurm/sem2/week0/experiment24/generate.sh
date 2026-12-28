#!/bin/bash
#SBATCH --job-name=wan-direction24
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:50:00
#SBATCH --output=wan-head14-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment24"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment24"
ROOT=$(mktemp -d "$OUTPUT_DIR/${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Results in $ROOT"
export TOKEN_RUN="$ROOT"
export SEED="${SEED:-42}" TOKEN_CFG=6 SGLANG_CACHE_DIT_ENABLED=false SGLANG_DIFFUSION_CFG_GATE_STEP=1
export PROMPT="${PROMPT:-a horse galloping across an open field}"
printf '%s\n' "$PROMPT" > "$ROOT/prompt.txt"
printf '%s\n' "$SEED" > "$ROOT/seed.txt"
python3 "$SCRIPT_DIR/capture.py" generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --num-gpus 1 \
  --attention-backend fa --encoder-parallel replicate \
  --enable-torch-compile false --enable-breakable-cuda-graph false \
  --dit-cpu-offload false --dit-layerwise-offload false \
  --prompt "$PROMPT" --seed "$SEED" --height 480 --width 832 \
  --num-frames 81 --fps 16 --num-inference-steps 50 \
  --guidance-scale "$TOKEN_CFG" --flow-shift 8 --save-output \
  --output-file-path "$TOKEN_RUN/video.mp4" --perf-dump-path "$TOKEN_RUN/perf.json" \
  </dev/null 2>&1 | tee "$TOKEN_RUN/run.log"
test -s "$TOKEN_RUN/video.mp4"
test -s "$TOKEN_RUN/measurements.npz"
python3 "$SCRIPT_DIR/analyze.py" "$ROOT/measurements.npz"

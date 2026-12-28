#!/bin/bash
#SBATCH --job-name=wan-relative27
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=wan-relative27-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment27"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment27"
ROOT=$(mktemp -d "$OUTPUT_DIR/suite_${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Results in $ROOT"
export SEED=42 TOKEN_CFG=6 SGLANG_CACHE_DIT_ENABLED=false SGLANG_DIFFUSION_CFG_GATE_STEP=1
for name in harp street; do
  PROMPT=$(awk -F $'\t' -v key="$name" '$1 == key {print $2}' "$REPO_DIR/slurm/sem2/week0/experiment12/prompts.tsv")
  test -n "$PROMPT"
  export PROMPT TOKEN_RUN="$ROOT/$name"
  mkdir "$TOKEN_RUN"
  echo "Capturing $name for seed $SEED"
  printf '%s\n' "$PROMPT" > "$TOKEN_RUN/prompt.txt"
  printf '%s\n' "$SEED" > "$TOKEN_RUN/seed.txt"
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
done
python3 -u "$SCRIPT_DIR/analyze.py" "$ROOT"

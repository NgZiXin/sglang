#!/bin/bash
#SBATCH --job-name=wan-ablate41
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=wan-ablate41-%A_%a.out
#SBATCH --array=0-1
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment41"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment41"
cases=(horse street)
CASE_NAME=${cases[${SLURM_ARRAY_TASK_ID:-0}]}
PROMPT=$(awk -F $'\t' -v key="$CASE_NAME" '$1 == key {print $2}' "$REPO_DIR/slurm/sem2/week0/experiment12/prompts.tsv")
test -n "$PROMPT"
SEED=42
ROOT=$(mktemp -d "$OUTPUT_DIR/${SLURM_ARRAY_JOB_ID:-manual}_${CASE_NAME}_XXXXXX")
export TOKEN_RUN SGLANG_CACHE_DIT_ENABLED=false SGLANG_DIFFUSION_CFG_GATE_STEP=1 TOKEN_CFG=6
echo "Results in $ROOT"
printf '%s\n' "$PROMPT" > "$ROOT/prompt.txt"
printf '%s\n' "$SEED" > "$ROOT/seed.txt"
cp "$SCRIPT_DIR/../experiment26/schedule.txt" "$ROOT/"
for mode in dense original perfect_kv perfect_output; do
  TOKEN_RUN="$ROOT/$mode"
  mkdir "$TOKEN_RUN"
  echo "Running $CASE_NAME $mode"
  python3 "$SCRIPT_DIR/generate.py" generate \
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
  test -s "$TOKEN_RUN/metrics.json"
  test -s "$TOKEN_RUN/perf.json"
done
python3 "$SCRIPT_DIR/report.py" "$ROOT"
# This temporary dense reference is only needed during the three comparisons.
rm -- "$ROOT/dense/trajectory.npy"

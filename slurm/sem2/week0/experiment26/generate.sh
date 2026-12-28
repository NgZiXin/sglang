#!/bin/bash
#SBATCH --job-name=wan-sqrt26
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=wan-sqrt26-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment26"
if [[ -z "${TOKEN_SWEEP_ROOT:-}" ]]; then
  setup_sglang_env
fi
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment26"
CASE_NAME="${1:-horse}"
export TOKEN_ALPHA="${2:-0.5}"
case "$TOKEN_ALPHA" in
  0.5|1) ;;
  *) echo "Expected alpha 0.5 or 1" >&2; exit 2 ;;
esac
case "$CASE_NAME" in
  horse|harp|street) ;;
  *) echo "Expected horse, harp or street" >&2; exit 2 ;;
esac
PROMPT=$(awk -F $'\t' -v key="$CASE_NAME" '$1 == key {print $2}' "$REPO_DIR/slurm/sem2/week0/experiment12/prompts.tsv")
test -n "$PROMPT"
SEED=42
if [[ -n "${TOKEN_SWEEP_ROOT:-}" ]]; then
  TOKEN_RUN="$TOKEN_SWEEP_ROOT/$CASE_NAME/alpha_$TOKEN_ALPHA"
  mkdir "$TOKEN_RUN"
else
  TOKEN_RUN=$(mktemp -d "$OUTPUT_DIR/${SLURM_JOB_ID:-manual}_${CASE_NAME}_alpha_${TOKEN_ALPHA}_XXXXXX")
fi
export TOKEN_RUN SGLANG_CACHE_DIT_ENABLED=false SGLANG_DIFFUSION_CFG_GATE_STEP=1
export TOKEN_CFG=6
echo "Results in $TOKEN_RUN"
printf '%s\n' "$PROMPT" > "$TOKEN_RUN/prompt.txt"
printf '%s\n' "$SEED" > "$TOKEN_RUN/seed.txt"
cp "$SCRIPT_DIR/schedule.txt" "$TOKEN_RUN/"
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
python3 "$SCRIPT_DIR/report.py" "$TOKEN_RUN"

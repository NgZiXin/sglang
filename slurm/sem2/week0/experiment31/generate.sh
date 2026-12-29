#!/bin/bash
#SBATCH --job-name=wan-kv31
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=wan-kv31-%j.out
set -euo pipefail
export TOKEN_KV_MODE=${1:-block_output}
case "$TOKEN_KV_MODE" in
  block_output|kv_only|residual) ;;
  *) echo "Expected block_output, kv_only or residual" >&2; exit 2 ;;
esac
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment31"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment31"
CASE_NAME=street
PROMPT=$(awk -F $'\t' -v key="$CASE_NAME" '$1 == key {print $2}' "$REPO_DIR/slurm/sem2/week0/experiment12/prompts.tsv")
test -n "$PROMPT"
SEED=42
TOKEN_RUN=$(mktemp -d "$OUTPUT_DIR/${SLURM_JOB_ID:-manual}_street_${TOKEN_KV_MODE}_XXXXXX")
export TOKEN_RUN SGLANG_CACHE_DIT_ENABLED=false SGLANG_DIFFUSION_CFG_GATE_STEP=1
export TOKEN_CFG=6
echo "KV mode $TOKEN_KV_MODE"
echo "Results in $TOKEN_RUN"
printf '%s\n' "$PROMPT" > "$TOKEN_RUN/prompt.txt"
printf '%s\n' "$SEED" > "$TOKEN_RUN/seed.txt"
cp "$SCRIPT_DIR/../experiment26/schedule.txt" "$TOKEN_RUN/"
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
python3 "$SCRIPT_DIR/../experiment26/report.py" "$TOKEN_RUN"

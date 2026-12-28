#!/bin/bash
#SBATCH --job-name=wan-polyrank23
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=wan-polyrank23-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment23"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment23"
mkdir -p "$OUTPUT_DIR"
ROOT=$(mktemp -d "$OUTPUT_DIR/${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Results in $ROOT"
SUITE="$ROOT"
cp "$SCRIPT_DIR/prompts.tsv" "$SUITE/"
SEED=42
export TOKEN_CFG=6 SGLANG_CACHE_DIT_ENABLED=false SGLANG_DIFFUSION_CFG_GATE_STEP=1
# Only a final dense latent is needed during the comparison.
REFERENCE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/wan_reference_XXXXXX")
export TOKEN_REFERENCE="$REFERENCE_DIR/dense.npy"
trap 'rm -f -- "$TOKEN_REFERENCE"; rmdir -- "$REFERENCE_DIR"' EXIT

run_case() {
  export TOKEN_MODE="$1" TOKEN_RUN="$ROOT/$1"
  mkdir "$TOKEN_RUN"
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
}

while IFS=$'\t' read -r name PROMPT; do
  ROOT="$SUITE/$name"
  mkdir "$ROOT"
  cp "$SCRIPT_DIR/schedule.txt" "$ROOT/"
  printf '%s\n' "$PROMPT" > "$ROOT/prompt.txt"
  printf '%s\n' "$SEED" > "$ROOT/seed.txt"
  echo "Generating $name for seed $SEED"
  run_case dense
  run_case historical_cfg
  run_case dynamic_sigma
done < "$SUITE/prompts.tsv"
python3 "$SCRIPT_DIR/compare.py" "$SUITE"

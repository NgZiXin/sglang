#!/bin/bash
#SBATCH --job-name=wan-inputs
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=wan-inputs-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment8"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment8"
ROOT=$(mktemp -d "$OUTPUT_DIR/${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Results in $ROOT"
PROMPT="${PROMPT:-a horse galloping across an open field}"
SEED="${SEED:-42}"
printf '%s\n' "$PROMPT" > "$ROOT/prompt.txt"
printf '%s\n' "$SEED" > "$ROOT/seed.txt"
export TOKEN_CFG=6 SGLANG_CACHE_DIT_ENABLED=false SGLANG_DIFFUSION_CFG_GATE_STEP=1
export WARMUP=8 TAIL=2 MAX_AGE=10
THRESHOLD="${REL_THRESHOLD:-0.10}"
# Only a final dense latent is needed during the comparison.
REFERENCE_DIR=$(mktemp -d "$TMPDIR/wan_reference_XXXXXX")
export TOKEN_REFERENCE="$REFERENCE_DIR/dense.npy"
trap 'rm -f -- "$TOKEN_REFERENCE"; rmdir -- "$REFERENCE_DIR"' EXIT

run_case() {
  export TOKEN_MODE="$1" TOKEN_THRESHOLD="$2" TOKEN_RUN="$ROOT/$1"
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
    2>&1 | tee "$TOKEN_RUN/run.log"
  test -s "$TOKEN_RUN/video.mp4"
  test -s "$TOKEN_RUN/metrics.json"
  test -s "$TOKEN_RUN/perf.json"
}

run_case dense 0
run_case raw "${RAW_THRESHOLD:-$THRESHOLD}"
run_case normalized "${NORM_THRESHOLD:-$THRESHOLD}"
run_case modulated "${MOD_THRESHOLD:-$THRESHOLD}"
run_case same_timestep "${SAME_THRESHOLD:-$THRESHOLD}"
run_case cfg_sigma "${CFG_THRESHOLD:-0.158489}"
python3 "$SCRIPT_DIR/compare.py" "$ROOT"

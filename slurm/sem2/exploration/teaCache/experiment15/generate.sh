#!/bin/bash
#SBATCH --job-name=wan-token-teacache-exp15
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:40:00
#SBATCH --output=wan-token-teacache-exp15-%j.out
set -euo pipefail

source "$HOME/cp4101/sglang/slurm/common.sh"
experiment="experiment15"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/exploration/teaCache/$experiment/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/exploration/teaCache/$experiment"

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
export TOKEN_TEA_CFG="$cfg"
export TOKEN_TEA_SEED="$seed"
export TOKEN_TEA_PROMPT="$prompt"
export TOKEN_TEA_WARMUP_STEPS="${WARMUP_STEPS:-10}"
export TOKEN_TEA_SENS_START_STEP="${SENS_START_STEP:-5}"
export TOKEN_TEA_S_MIN="${S_MIN:-0.001}"
export TOKEN_TEA_S_MAX="${S_MAX:-1.0}"
export TOKEN_TEA_USE_RET_STEPS="${USE_RET_STEPS:-true}"
export TOKEN_TEA_START_SKIPPING="${START_SKIPPING:-5}"
export TOKEN_TEA_FULL_FALLBACK_FRAC="${FULL_FALLBACK_FRAC:-1.0}"
export TOKEN_TEA_FULL_REFRESH_INTERVAL="${FULL_REFRESH_INTERVAL:-8}"
export TOKEN_TEA_SENS_COMBINE="${SENS_COMBINE:-cfg}"
export TOKEN_TEA_RECALIB_ALPHA="${RECALIB_ALPHA:-1.0}"

# Disable DeepGEMM JIT (not needed for bf16 Wan 2.1 1.3B) and populate CUDA_HOME if missing
export SGLANG_ENABLE_JIT_DEEPGEMM=0
if [ -z "${CUDA_HOME:-}" ]; then
  if command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  elif [ -d /usr/local/cuda ]; then
    export CUDA_HOME=/usr/local/cuda
  fi
fi

run_root="$OUTPUT_DIR"
for threshold in 0.04 0.08; do
  (
    OUTPUT_DIR="$run_root/threshold_$threshold"
    mkdir -p "$OUTPUT_DIR"
    export TOKEN_TEACACHE_DIR="$OUTPUT_DIR"
    export TOKEN_TEA_THRESH="$threshold"
    exec > >(tee -a "$OUTPUT_DIR/run.log") 2>&1

    printf '%s\n' "$prompt" > "$OUTPUT_DIR/prompt.txt"
    printf '%s\n' "$seed" > "$OUTPUT_DIR/seed.txt"

    echo "Writing Token-Wise TeaCache ($experiment, single warmup interval, accumulated relative velocity (rolling reference) using $TOKEN_TEA_SENS_COMBINE, alpha=$TOKEN_TEA_RECALIB_ALPHA) outputs to $OUTPUT_DIR"
    echo "CUDA_HOME=${CUDA_HOME:-<unset>} | SGLANG_ENABLE_JIT_DEEPGEMM=$SGLANG_ENABLE_JIT_DEEPGEMM"
    echo "prompt=$prompt | seed=$seed | cfg=$cfg | thresh=$TOKEN_TEA_THRESH | warmup=$TOKEN_TEA_WARMUP_STEPS | sens_start=$TOKEN_TEA_SENS_START_STEP | s=[$TOKEN_TEA_S_MIN, $TOKEN_TEA_S_MAX] | full_refresh_interval=$TOKEN_TEA_FULL_REFRESH_INTERVAL | sens_combine=$TOKEN_TEA_SENS_COMBINE | recalib_alpha=$TOKEN_TEA_RECALIB_ALPHA"

    python3 "$SCRIPT_DIR/token_teacache_runner.py" generate \
      --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --num-gpus 1 \
      --attention-backend fa --encoder-parallel replicate \
      --enable-torch-compile false --enable-breakable-cuda-graph false \
      --dit-cpu-offload false --dit-layerwise-offload false \
      --prompt "$prompt" --seed "$seed" --height 480 --width 832 \
      --num-frames 81 --fps 16 --num-inference-steps 50 \
      --guidance-scale "$cfg" --flow-shift 8 --save-output \
      --output-file-path "$OUTPUT_DIR/token_teacache.mp4" \
      --perf-dump-path "$OUTPUT_DIR/perf.json"

    echo "Done. Results in $OUTPUT_DIR"
    ls -lh "$OUTPUT_DIR"
  )
done

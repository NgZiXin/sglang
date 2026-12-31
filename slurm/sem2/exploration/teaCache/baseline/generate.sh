#!/bin/bash
#SBATCH --job-name=wan-vanilla-teacache
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:50:00
#SBATCH --output=wan-vanilla-teacache-%j.out
set -euo pipefail

source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/exploration/teaCache/baseline/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/exploration/teaCache/baseline"

# Match sem2/hsa/horse.json & sem2/exploration/teaCache defaults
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
export TEACACHE_THRESH="${TEA_THRESH:-0.08}"

mkdir -p "$OUTPUT_DIR"
# Mirror all stdout/stderr into the run directory as well as the Slurm .out file
exec > >(tee -a "$OUTPUT_DIR/run.log") 2>&1

# Disable DeepGEMM JIT (not needed for bf16 Wan 2.1 1.3B) and populate CUDA_HOME if missing
export SGLANG_ENABLE_JIT_DEEPGEMM=0
if [ -z "${CUDA_HOME:-}" ]; then
  if command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  elif [ -d /usr/local/cuda ]; then
    export CUDA_HOME=/usr/local/cuda
  fi
fi

printf '%s\n' "$prompt" > "$OUTPUT_DIR/prompt.txt"
printf '%s\n' "$seed" > "$OUTPUT_DIR/seed.txt"

echo "Writing vanilla TeaCache baseline outputs to $OUTPUT_DIR"
echo "CUDA_HOME=${CUDA_HOME:-<unset>} | SGLANG_ENABLE_JIT_DEEPGEMM=$SGLANG_ENABLE_JIT_DEEPGEMM"
echo "prompt=$prompt | seed=$seed | cfg=$cfg | thresh=$TEACACHE_THRESH"

python3 "$SCRIPT_DIR/run_vanilla_teacache.py" generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers --num-gpus 1 \
  --attention-backend fa --encoder-parallel replicate \
  --enable-torch-compile false --enable-breakable-cuda-graph false \
  --dit-cpu-offload false --dit-layerwise-offload false \
  --enable-teacache \
  --prompt "$prompt" --seed "$seed" --height 480 --width 832 \
  --num-frames 81 --fps 16 --num-inference-steps 50 \
  --guidance-scale "$cfg" --flow-shift 8 --save-output \
  --output-file-path "$OUTPUT_DIR/vanilla_teacache.mp4" \
  --perf-dump-path "$OUTPUT_DIR/perf.json"

echo "Done. Results in $OUTPUT_DIR"
ls -lh "$OUTPUT_DIR"

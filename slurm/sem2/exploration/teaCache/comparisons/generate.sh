#!/bin/bash
#SBATCH --job-name=wan-tea-compare
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=wan-tea-compare-%j.out
set -euo pipefail

source "$HOME/cp4101/sglang/slurm/common.sh"
base="$SCRATCH/sglang/outputs/sem2/exploration/teaCache/comparisons"
OUTPUT_DIR="${COMPARISON_DIR:-$base/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}}"
setup_sglang_env
cd "$REPO_DIR/slurm/sem2/exploration/teaCache/comparisons"
export SGLANG_ENABLE_JIT_DEEPGEMM=0
if [[ -z "${CUDA_HOME:-}" ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
  elif [[ -d /usr/local/cuda ]]; then
    export CUDA_HOME=/usr/local/cuda
  fi
fi
echo "Benchmark directory $OUTPUT_DIR"
python3 -c 'import numpy, cv2'
python3 benchmark.py "$OUTPUT_DIR"
python3 compare.py "$OUTPUT_DIR"

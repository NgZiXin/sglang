#!/bin/bash
#SBATCH --job-name=wan-sweep26
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=wan-sweep26-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment26"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment26"
TOKEN_SWEEP_ROOT=$(mktemp -d "$OUTPUT_DIR/sweep_${SLURM_JOB_ID:-manual}_XXXXXX")
export TOKEN_SWEEP_ROOT
echo "Sweep results in $TOKEN_SWEEP_ROOT"
for prompt in horse harp street; do
  mkdir "$TOKEN_SWEEP_ROOT/$prompt"
  for alpha in 0.5 1; do
    echo "Running $prompt with alpha=$alpha"
    bash "$SCRIPT_DIR/generate.sh" "$prompt" "$alpha"
  done
done
python3 "$SCRIPT_DIR/report.py" --sweep "$TOKEN_SWEEP_ROOT"

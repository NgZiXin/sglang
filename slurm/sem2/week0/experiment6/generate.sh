#!/bin/bash
#SBATCH --job-name=wan-warmup
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=wan-warmup-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment6"
setup_sglang_env
ROOT=$(mktemp -d "$OUTPUT_DIR/${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Results in $ROOT"
python3 -u "$REPO_DIR/slurm/sem2/week0/experiment6/sweep.py" "$ROOT"

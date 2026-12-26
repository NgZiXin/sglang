#!/bin/bash
#SBATCH --job-name=wan-replay
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=wan-replay-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment12"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment12"
ROOT=$(mktemp -d "$OUTPUT_DIR/${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Results in $ROOT"
TOKEN_RUN="$ROOT" bash "$SCRIPT_DIR/capture_case.sh"
python3 "$SCRIPT_DIR/analyze.py" "$ROOT/measurements.npz"

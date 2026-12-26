#!/bin/bash
#SBATCH --job-name=wan-replay-suite
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=wan-replay-suite-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment12"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment12"
ROOT=$(mktemp -d "$OUTPUT_DIR/suite_${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Results in $ROOT"
python3 -u "$SCRIPT_DIR/suite.py" "$ROOT" --generate

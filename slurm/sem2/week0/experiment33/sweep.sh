#!/bin/bash
#SBATCH --job-name=wan-lambda33
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=wan-lambda33-%j.out
set -euo pipefail
SIGNAL=${1:-absolute}
case "$SIGNAL" in
  absolute|relative) ;;
  *) echo "Expected absolute or relative" >&2; exit 2 ;;
esac
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment33"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment33"
ROOT=$(mktemp -d "$OUTPUT_DIR/sweep_${SIGNAL}_${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Results in $ROOT"
python3 -u "$SCRIPT_DIR/sweep.py" "$ROOT" "$SIGNAL"

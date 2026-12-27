#!/bin/bash
#SBATCH --job-name=wan-cfg16-sweep
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=wan-cfg16-sweep-%j.out
set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment16"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment16"
ROOT=$(mktemp -d "$OUTPUT_DIR/sweep_${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Results in $ROOT"
# Optional space-separated thresholds after the script name.
if (( $# == 0 )); then
  set -- 0.158489 0.18 0.20 0.25 0.30
fi
python3 -u "$SCRIPT_DIR/run.py" "$ROOT" --thresholds "$@"

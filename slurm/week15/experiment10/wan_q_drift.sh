#!/bin/bash
#SBATCH --job-name=wan-q-drift
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --output=wan-q-drift-%j.out

set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
export OUTPUT_DIR="${OUTPUT_DIR:-$SCRATCH/sglang/outputs/week15/experiment10/${SLURM_JOB_ID:-manual}}"
setup_sglang_env

python3 -u "$REPO_DIR/slurm/week15/experiment10/wan_q_drift.py" \
  --fn 4 \
  --probe-layers 1,2,4 \
  --mask-step 2 \
  --probe-end-step 18 \
  --attention-mass 0.90 \
  --output-dir "$OUTPUT_DIR" \
  "$@" 2>&1 | tee "$OUTPUT_DIR/experiment.log"

test -s "$OUTPUT_DIR/a_full.mp4"
test -s "$OUTPUT_DIR/b_chai_dense.mp4"
test -s "$OUTPUT_DIR/q_drift.csv"
test -s "$OUTPUT_DIR/frozen_mask.npz"
echo "Experiment completed. Outputs: $OUTPUT_DIR"

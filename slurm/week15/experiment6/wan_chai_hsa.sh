#!/bin/bash
#SBATCH --job-name=wan-chai-piano-full-context
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:00:00
#SBATCH --output=wan-chai-piano-full-context-%j.out

set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
export OUTPUT_DIR="${OUTPUT_DIR:-$SCRATCH/sglang/outputs/week15/experiment6/${SLURM_JOB_ID:-manual}}"
setup_sglang_env

# One fixed prompt pair: "A person is playing harp" -> "A person is playing piano".
# Source and target both use 50 steps. Add --dense-control for a matched dense B.
# Partial piano queries attend all target K/V; block 1 has no source injection.
python3 -u "$REPO_DIR/slurm/week15/experiment6/wan_chai_hsa.py" \
  --model-path "Wan-AI/Wan2.1-T2V-1.3B-Diffusers" \
  --steps-a 50 \
  --steps-b 50 \
  --height 480 \
  --width 832 \
  --num-frames 81 \
  --fps 16 \
  --flow-shift 8 \
  --guidance-scale 6 \
  --seed 42 \
  --piano-fractions 0.75 0.50 0.25 \
  --mask-layers 5,10,15,20,25,30 \
  --mask-spatial-radius 0 \
  --mask-temporal-radius 0 \
  --output-dir "$OUTPUT_DIR" \
  "$@" 2>&1 | tee "$OUTPUT_DIR/experiment.log"

test -s "$OUTPUT_DIR/a_full.mp4"
test -s "$OUTPUT_DIR/b_chai_hsa.mp4"
echo "Experiment completed. Outputs: $OUTPUT_DIR"

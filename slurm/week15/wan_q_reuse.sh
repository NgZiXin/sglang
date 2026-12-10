#!/bin/bash
#SBATCH --job-name=wan-q-reuse
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=wan-q-reuse-%j.out

set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
export OUTPUT_DIR="$SCRATCH/sglang/outputs/week15/q_reuse/${SLURM_JOB_ID:-manual}"
setup_sglang_env

MODEL_PATH="${MODEL_PATH:-Wan-AI/Wan2.1-T2V-1.3B-Diffusers}"
NUM_FRAMES=81
FPS=16
FLOW_SHIFT=8
GUIDANCE_SCALE=6
SEED=42
HEIGHT=480
WIDTH=832
STEPS_A=50
STEPS_B="${STEPS_B:-50}"
# One-based source evaluation, not the scheduler timestep. With flow shift 8,
# step 48/50 is a lower-noise anchor (not a clean-video forward pass).
SOURCE_Q_STEP="${SOURCE_Q_STEP:-48}"
# Wan paper setting: first 60% of target evaluations (1..30 of 50).
TARGET_Q_START="${TARGET_Q_START:-1}"
TARGET_Q_END="${TARGET_Q_END:-$((STEPS_B * 3 / 5))}"
# One-based inclusive layers: 20..30 corresponds to Python blocks[19:30].
Q_LAYER_START=20
Q_LAYER_END=30

# A is quoted from the paper's Section 3 example. B is our proposed target,
# inspired by the paper's horse-to-giraffe motion-transfer example.
PROMPT_A="${PROMPT_A:-A horse galloping in the savanna}"
PROMPT_B="${PROMPT_B:-A giraffe running across the savanna}"

python3 -u "$REPO_DIR/slurm/week15/wan_q_reuse.py" \
  --model-path "$MODEL_PATH" \
  --prompt-a "$PROMPT_A" --prompt-b "$PROMPT_B" \
  --steps-a "$STEPS_A" --steps-b "$STEPS_B" \
  --source-q-step "$SOURCE_Q_STEP" \
  --target-q-start "$TARGET_Q_START" --target-q-end "$TARGET_Q_END" \
  --q-layer-start "$Q_LAYER_START" --q-layer-end "$Q_LAYER_END" \
  --height "$HEIGHT" --width "$WIDTH" --num-frames "$NUM_FRAMES" \
  --fps "$FPS" --flow-shift "$FLOW_SHIFT" \
  --guidance-scale "$GUIDANCE_SCALE" --seed "$SEED" \
  --output-dir "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/experiment.log"

echo "Completed: $OUTPUT_DIR"

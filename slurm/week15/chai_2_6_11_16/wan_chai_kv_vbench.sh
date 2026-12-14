#!/bin/bash
#SBATCH --job-name=chai-2-3-4-5-6-11-16
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1:20:00
#SBATCH --output=chai-2-3-4-5-6-11-16-%j.out

set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
export OUTPUT_DIR="$SCRATCH/sglang/outputs/week15/chai_2_3_4_5_6_11_16/${SLURM_JOB_ID:-manual}"

# Fixed experiment settings. A records the cache; B reuses it.
MODEL_PATH="Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
STEPS_A=50
STEPS_B=14
# B: 999, 997, 994, 992, 989, 986, 969, 949, 923, 888, 842, 774, 666, 470.
# Replace block-0 K/V at B steps 2-8 using A steps 2, 3, 4, 5, 6, 11, 16.
HEIGHT=480
WIDTH=832
NUM_FRAMES=81
FPS=16
FLOW_SHIFT=8
GUIDANCE_SCALE=6

setup_sglang_env

PROMPT_MANIFEST="$OUTPUT_DIR/prompts.json"
cp "$REPO_DIR/slurm/week12/experiment4/p10_multiple_objects.json" "$PROMPT_MANIFEST"

# prompt_en is the target B prompt used by VBench; prompt_a supplies the cache.
PROMPTS=$(python3 - "$PROMPT_MANIFEST" <<'PY'
import json
import sys

with open(sys.argv[1]) as file:
    manifest = json.load(file)
for prompt in manifest:
    print(prompt["prompt_id"], prompt["prompt_a"], prompt["prompt_en"],
          42, 0, sep="\t")
PY
)

RUN_DIR="$OUTPUT_DIR/flow_shift_$FLOW_SHIFT"
mkdir -p "$RUN_DIR/videos"

while IFS=$'\t' read -r PAIR_ID PROMPT_A PROMPT_B SEED SAMPLE_INDEX; do
  PAIR_OUTPUT_DIR="$RUN_DIR/${PAIR_ID}/seed_$SEED"
  mkdir -p "$PAIR_OUTPUT_DIR"
  printf '\nRunning pair %s with seed %s\nA: %s\nB: %s\nOutputs: %s\n' \
    "$PAIR_ID" "$SEED" "$PROMPT_A" "$PROMPT_B" "$PAIR_OUTPUT_DIR"

  python3 -u "$REPO_DIR/slurm/week15/chai_2_6_11_16/wan_chai_kv_vbench.py" \
    --model-path "$MODEL_PATH" \
    --prompt-a "$PROMPT_A" \
    --prompt-b "$PROMPT_B" \
    --seed "$SEED" \
    --steps-a "$STEPS_A" \
    --steps-b "$STEPS_B" \
    --flow-shift "$FLOW_SHIFT" \
    --guidance-scale "$GUIDANCE_SCALE" \
    --height "$HEIGHT" \
    --width "$WIDTH" \
    --num-frames "$NUM_FRAMES" \
    --fps "$FPS" \
    --output-dir "$PAIR_OUTPUT_DIR" 2>&1 | tee "$PAIR_OUTPUT_DIR/experiment.log"

  GENERATED_VIDEO="$PAIR_OUTPUT_DIR/b_chai_kv.mp4"
  if ! test -s "$GENERATED_VIDEO"; then
    echo "ERROR: Generated video is missing or empty: $GENERATED_VIDEO" >&2
    exit 1
  fi
  # Only cached B videos go into the evaluation directory, using VBench names.
  cp "$GENERATED_VIDEO" "$RUN_DIR/videos/${PROMPT_B}-${SAMPLE_INDEX}.mp4"
done <<< "$PROMPTS"

# run_vbench_evaluation \
#   --video-dir "$RUN_DIR/videos" \
#   --manifest "$PROMPT_MANIFEST" \
#   --output-file "$RUN_DIR/vbench_scores.json"

echo "Experiment completed. Outputs: $RUN_DIR"

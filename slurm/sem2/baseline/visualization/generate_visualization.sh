#!/bin/bash
#SBATCH --job-name=wan-full-velocity
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:50:00
#SBATCH --output=wan-full-velocity-%j.out

set -euo pipefail

source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="${VELOCITY_VIZ_OUTPUT_DIR:-$SCRATCH/sglang/outputs/sem2/baseline/visualization/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}}"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/baseline/visualization"
NUM_STEPS="${VELOCITY_VIZ_STEPS:-50}"
export VELOCITY_VIZ_STEPS="$NUM_STEPS"
export VELOCITY_VIZ_DIR="$OUTPUT_DIR"
if [[ -e "$OUTPUT_DIR/velocities.npz" ]]; then
  echo "Use a new output directory: $OUTPUT_DIR/velocities.npz already exists" >&2
  exit 1
fi
python3 -c 'import numpy; from PIL import Image'

PROMPT_CONFIG=$(python3 - "$REPO_DIR/slurm/sem2/hsa/horse.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    config = json.load(f)
print(config["seed"])
print(config["prompts"][0]["prompt_en"])
PY
)
SEED="${PROMPT_CONFIG%%$'\n'*}"
PROMPT="${PROMPT_CONFIG#*$'\n'}"

printf '%s\n' "$PROMPT" > "$OUTPUT_DIR/prompt.txt"
printf '%s\n' "$SEED" > "$OUTPUT_DIR/seed.txt"
python3 - "$OUTPUT_DIR" "$NUM_STEPS" "$SEED" "$PROMPT" <<'PYCONFIG'
import json
import sys
from pathlib import Path
config = dict(model="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", num_gpus=1,
              num_inference_steps=int(sys.argv[2]), seed=int(sys.argv[3]),
              prompt=sys.argv[4], height=480, width=832, num_frames=81,
              fps=16, guidance_scale=6, flow_shift=8,
              source_script="slurm/generate_wan_t2v.sh", scheduler="UniPC")
(Path(sys.argv[1]) / "generation_config.json").write_text(json.dumps(config, indent=2))
PYCONFIG

python3 "$SCRIPT_DIR/capture_velocity.py" generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --num-gpus 1 \
  --prompt "$PROMPT" \
  --seed "$SEED" \
  --height 480 \
  --width 832 \
  --num-frames 81 \
  --fps 16 \
  --num-inference-steps "$NUM_STEPS" \
  --guidance-scale 6 \
  --flow-shift 8 \
  --save-output \
  --output-file-path "$OUTPUT_DIR/wan_t2v_${SLURM_JOB_ID:-manual}.mp4"

# The full capture supports any lag later. Initially render the Figure 6 metric.
python3 "$SCRIPT_DIR/plot_velocity.py" "$OUTPUT_DIR/velocities.npz" \
  --lag 1 --metric relative-l1 --expected-steps "$NUM_STEPS"
echo "Video, full velocities, configuration and plots: $OUTPUT_DIR"

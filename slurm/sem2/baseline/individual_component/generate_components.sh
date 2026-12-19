#!/bin/bash
#SBATCH --job-name=wan-components
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:50:00
#SBATCH --output=wan-components-%j.out

set -euo pipefail
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/baseline/individual_component/${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/baseline/individual_component"
export COMPONENT_DIR="$OUTPUT_DIR"
export COMPONENT_STEPS="${COMPONENT_STEPS:-50}"
export MPLBACKEND=Agg
if [[ -e "$OUTPUT_DIR/steps.csv" || -e "$OUTPUT_DIR/blocks.csv" ]]; then
  echo "Refusing to append to existing measurements in $OUTPUT_DIR" >&2
  exit 1
fi
python3 -c 'import matplotlib.pyplot, numpy, torch'
CONFIG=$(python3 - "${PROMPT_FILE:-$REPO_DIR/slurm/sem2/hsa/horse.json}" "${PROMPT_INDEX:-0}" <<'PY'
import json, os, sys
from pathlib import Path
assert int(os.environ["COMPONENT_STEPS"]) >= 2, "Need at least two steps"
config = json.loads(Path(sys.argv[1]).read_text())
print(os.environ.get("COMPONENT_SEED", config["seed"]))
print(config["prompts"][int(sys.argv[2])]["prompt_en"])
PY
)
SEED="${CONFIG%%$'\n'*}"
PROMPT="${CONFIG#*$'\n'}"
printf '%s\n' "$PROMPT" > "$OUTPUT_DIR/prompt.txt"
printf '%s\n' "$SEED" > "$OUTPUT_DIR/seed.txt"
printf '%s\n' "$COMPONENT_STEPS" > "$OUTPUT_DIR/num_steps.txt"
echo "Saving measurements to $OUTPUT_DIR"

python3 "$SCRIPT_DIR/capture_components.py" generate \
  --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --num-gpus 1 --prompt "$PROMPT" --seed "$SEED" \
  --height 480 --width 832 --num-frames 81 --fps 16 \
  --num-inference-steps "$COMPONENT_STEPS" --guidance-scale 6 --flow-shift 8 \
  --save-output --output-file-path "$OUTPUT_DIR/wan_t2v.mp4"

python3 "$SCRIPT_DIR/plot_components.py" "$OUTPUT_DIR"

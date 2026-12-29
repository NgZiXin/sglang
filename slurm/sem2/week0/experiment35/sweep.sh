#!/bin/bash
#SBATCH --job-name=wan-tea35
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=wan-tea35-%j.out
set -euo pipefail
if (( $# == 0 )); then set -- 0.04 0.06 0.08 0.10 0.12; fi
python3 - "$@" <<'PY'
import sys, re, math
args = sys.argv[1:]
if not all(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", s) and 0 < float(s) < math.inf for s in args):
    sys.exit("Expected positive decimal thresholds")
if len(set(map(float, args))) != len(args):
    sys.exit("Duplicate thresholds")
PY
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment35"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment35"
ROOT=$(mktemp -d "$OUTPUT_DIR/sweep_${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Sweep results in $ROOT"
for policy in dense "$@"; do
  bash "$SCRIPT_DIR/generate.sh" "$ROOT" "$policy"
  python3 "$SCRIPT_DIR/summarize.py" "$ROOT"
done

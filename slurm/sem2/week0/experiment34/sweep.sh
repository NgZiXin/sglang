#!/bin/bash
#SBATCH --job-name=wan-age34
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=wan-age34-%j.out
set -euo pipefail
if (( $# == 0 )); then set -- age_0.5 age_0.75 age_1 periodic_4; fi
for policy in "$@"; do
  case "$policy" in
    age_0.5|age_0.75|age_1|periodic_4) ;;
    *) echo "Unknown policy $policy" >&2; exit 2 ;;
  esac
done
source "$HOME/cp4101/sglang/slurm/common.sh"
OUTPUT_DIR="$SCRATCH/sglang/outputs/sem2/week0/experiment34"
setup_sglang_env
SCRIPT_DIR="$REPO_DIR/slurm/sem2/week0/experiment34"
ROOT=$(mktemp -d "$OUTPUT_DIR/sweep_${SLURM_JOB_ID:-manual}_XXXXXX")
echo "Sweep results in $ROOT"
for policy in "$@"; do
  bash "$SCRIPT_DIR/generate.sh" "$ROOT" "$policy"
  python3 "$SCRIPT_DIR/summarize.py" "$ROOT"
done

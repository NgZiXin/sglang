#!/bin/bash
#SBATCH --job-name=wan-token-teacache-exp10
#SBATCH --partition=gpu
#SBATCH --gpus=h100-96
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:40:00
#SBATCH --output=wan-token-teacache-exp10-%j.out
set -euo pipefail

source "$HOME/cp4101/sglang/slurm/common.sh"
setup_dir="$REPO_DIR/slurm/sem2/exploration/teaCache"
source "$setup_dir/experiment9/run_thresholds.sh" experiment10

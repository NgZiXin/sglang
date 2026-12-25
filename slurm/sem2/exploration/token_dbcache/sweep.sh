#!/bin/bash
# Run with bash sweep.sh. Each submission inherits PROMPT and SEED.
set -euo pipefail
cd "$(dirname "$0")"
for prompt in \
  "a horse galloping across an open field" \
  "a still camera watches a candle flame flicker on a wooden table" \
  "an aerial camera flies rapidly over a crowded city street at night"
do
  for seed in 42 123; do
    PROMPT="$prompt" SEED="$seed" sbatch --export=ALL generate.sh
  done
done

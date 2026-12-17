#!/usr/bin/env python3
"""Resample one-sixth of latent tokens on partial steps of a 20-step Euler run.

The first/last two steps and every fourth middle step compute all tokens.
Each remaining step samples
without replacement, independently of other steps, using a separate seeded RNG.
Both CFG branches and every block share the same subset for that step.
This uses about 25% of the 40-step reference token computation; runtime is measured separately.

Usage: sbatch slurm/sem2/hsa/25random/run_hsa.sh [step-random|off]
Direct CLI: python slurm/sem2/hsa/25random/hsa.py generate ...
    --num-inference-steps 20 --flow-shift 8 --guidance-scale 6
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsa50.hsa import install_hsa, main

if __name__ == "__mp_main__" and "HSA_MODE" in os.environ:
    install_hsa(os.environ["HSA_MODE"], num_steps=20)

if __name__ == "__main__":
    main(num_steps=20, default_mode="step-random")

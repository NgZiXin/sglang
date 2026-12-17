#!/usr/bin/env python3
"""Resample one-sixth of latent tokens on partial steps of a 40-step Euler run.

The first/last four steps and every fourth middle step compute all tokens.
Each remaining step samples
without replacement, independently of other steps, using a separate seeded RNG.
Both CFG branches and every block share the same subset for that step.
This uses about 50% of full token computation; runtime is measured separately.

Usage: sbatch slurm/sem2/hsa/50random/run_hsa.sh [step-random|off]
Direct CLI: python slurm/sem2/hsa/50random/hsa.py generate ...
    --num-inference-steps 40 --flow-shift 8 --guidance-scale 6
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsa50.hsa import install_hsa, main

if __name__ == "__mp_main__" and "HSA_MODE" in os.environ:
    install_hsa(os.environ["HSA_MODE"])

if __name__ == "__main__":
    main(default_mode="step-random")

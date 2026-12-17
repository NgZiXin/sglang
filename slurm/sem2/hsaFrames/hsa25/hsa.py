#!/usr/bin/env python3
"""Frame-level HSA-25: 20 Euler steps, random 16% full-rate / 84% quarter-rate latent frames.

Usage: python slurm/sem2/hsaFrames/hsa25/hsa.py generate --num-inference-steps 20 ...
The default mode is random; --hsa-mode off runs a full-compute 20-step baseline.
The first/last two steps are full-compute. Reuse the sibling hsa50 implementation
for KV caching, CFG separation, Euler integration, and request cleanup.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hsaFrames.hsa50.hsa import install_hsa, main

if __name__ == "__mp_main__" and "HSA_FRAMES_MODE" in os.environ:
    install_hsa(os.environ["HSA_FRAMES_MODE"], num_steps=20)

if __name__ == "__main__":
    main(num_steps=20)

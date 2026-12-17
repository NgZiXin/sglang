#!/usr/bin/env python3
"""40-step Euler sweep targeting 25% of full token computation.

sbatch slurm/sem2/hsa/hsa25_40step_schedule/run_hsa.sh
Direct: python .../hsa.py generate --full-steps 6 --num-inference-steps 40 ...

First/last two steps are always full; extra full steps are uniformly spaced
between them. Partial steps independently sample (10-F)/(40-F) of latent tokens.
Reuse the existing HSA cache/Euler code without changing its experiment defaults.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsa50 import hsa as shared


def full_step_indices(total):
    if total not in range(5, 10):
        raise ValueError("Total full steps must be between 5 and 9")
    middle = total - 4
    return {0, 1, 38, 39} | {
        round(1 + 37 * i / (middle + 1)) for i in range(1, middle + 1)
    }


class SweepState(shared.HSAState):
    def __init__(self, mode, seed, token_count, num_steps=40):
        if num_steps != 40 or mode not in ("off", "step-random"):
            raise ValueError("This sweep requires 40 steps and off/step-random mode")
        super().__init__(mode, seed, token_count, num_steps)
        total = int(os.environ.get("HSA_FULL_STEPS", "6"))
        self.full_indices = full_step_indices(total)
        self.partial_count = (token_count * (10 - total) + (40 - total) - 1) // (
            40 - total
        )
        if mode != "off":
            print(
                f"HSA sweep full steps (one-based)={sorted(i + 1 for i in self.full_indices)}; "
                f"partial tokens={self.partial_count}/{token_count}",
                flush=True,
            )

    def full_step(self):
        return self.mode == "off" or self.step in self.full_indices

    def select_active(self, device):
        if self.full_step():
            return None
        if self.selected_step != self.step:
            self.baseline = (
                torch.randperm(self.token_count, generator=self.generator)[
                    : self.partial_count
                ]
                .sort()
                .values
            )
            self.selected_step = self.step
        return self.baseline.to(device)


def install(mode):
    shared.HSAState = SweepState
    shared.install_hsa(mode)


if __name__ == "__mp_main__" and "HSA_MODE" in os.environ:
    install(os.environ["HSA_MODE"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--full-steps", type=int, choices=range(5, 10), default=6)
    args, remaining = parser.parse_known_args()
    os.environ["HSA_FULL_STEPS"] = str(args.full_steps)
    sys.argv[1:] = remaining
    # shared.main installs the request wrapper using this local state class.
    shared.HSAState = SweepState
    shared.main(default_mode="step-random")

#!/usr/bin/env python3
"""40-step Euler schedule targeting 25% token computation.

Full-compute indices (zero-based): 0, 1, 2, 3, 36, 37, 38, 39.
Every other step independently samples 6.25% of latent tokens, rounded up.
Both CFG branches share each step's subset. Only the first and last four
steps compute all tokens; the 32 middle steps have no full refreshes.

Usage: sbatch slurm/sem2/hsa/hsa25_40step_schedule/run_hsa.sh
Direct: python .../hsa.py generate --num-inference-steps 40 ...
Optional --hsa-mode off runs the full-compute Euler-40 baseline.
"""

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsa50 import hsa as shared

FULL_STEPS = frozenset({0, 1, 2, 3, 36, 37, 38, 39})


class ScheduleState(shared.HSAState):
    def __init__(self, mode, seed, token_count, num_steps=40):
        if num_steps != 40 or mode not in ("off", "step-random"):
            raise ValueError(
                "This experiment requires 40 steps and off/step-random mode"
            )
        super().__init__(mode, seed, token_count, num_steps)
        self.partial_count = (token_count + 15) // 16
        if mode != "off":
            print(
                f"HSA full steps (zero-based)={sorted(FULL_STEPS)}; "
                f"partial tokens={self.partial_count}/{token_count}",
                flush=True,
            )

    def full_step(self):
        return self.mode == "off" or self.step in FULL_STEPS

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
    shared.HSAState = ScheduleState
    shared.install_hsa(mode)


if __name__ == "__mp_main__" and "HSA_MODE" in os.environ:
    install(os.environ["HSA_MODE"])

if __name__ == "__main__":
    shared.HSAState = ScheduleState
    shared.main(default_mode="step-random")

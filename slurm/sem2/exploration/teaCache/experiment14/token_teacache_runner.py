"""Experiment 14: one continuous warmup interval, then experiment 10 recalibration."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment7.token_teacache_runner import BRANCHES
from experiment10.token_teacache_runner import TokenTeaCache as Experiment10, install


class TokenTeaCache(Experiment10):
    velocity_estimator = "accumulated_l1_single_warmup_then_full_intervals"

    def __init__(self, steps: int, out_dir: Path) -> None:
        super().__init__(steps, out_dir)
        if not 2 <= self.sens_start_step <= self.warmup_steps <= steps:
            raise ValueError("Expected 2 <= sens_start_step <= warmup_steps <= steps")
        self.warmup_scale = {}
        self.warmup_path = {}
        self.warmup_delta = 0.0

    def _commit(self) -> None:
        step = self.t + 1
        if self.sens_start_step <= step <= self.warmup_steps:
            # Read the preceding projection before experiment 10 advances it.
            # This interval survives all full passes and includes skipped steps.
            self.warmup_delta += self.delta_t
            for b in BRANCHES:
                previous = self.last_projection[b].float()
                if step == self.sens_start_step:
                    scale = previous.abs().mean(dim=-1).clamp_min(self.eps)
                    self.warmup_scale[b] = scale
                    self.warmup_path[b] = torch.zeros_like(scale)
                change = (self.pending[b]["out"].float() - previous).abs()
                self.warmup_path[b].add_(change.mean(dim=-1))

        # Preserve the parent's full-pass reference and unfinished interval
        # for online recalibration, including when the last warmup step skips.
        super()._commit()

    def _finalize_sensitivity(self) -> None:
        # Replace the parent's full-pair samples with one sample per branch.
        self.sens_sample_steps.clear()
        self.sens_sample_prev_steps.clear()
        self.sens_sample_deltas.clear()
        for b in BRANCHES:
            self.sens_samples[b].clear()

        if math.isfinite(self.warmup_delta) and self.warmup_delta > self.eps:
            for b in BRANCHES:
                relative = self.warmup_path[b] / self.warmup_scale[b]
                self.sens_samples[b].append(relative.squeeze(0) / (self.warmup_delta + self.eps))
            self.sens_sample_prev_steps.append(self.sens_start_step - 1)
            self.sens_sample_steps.append(self.warmup_steps)
            self.sens_sample_deltas.append(self.warmup_delta)

        # Reuse the original CFG weights, clamping, fallback and NPZ format.
        super()._finalize_sensitivity()
        self.warmup_scale.clear()
        self.warmup_path.clear()


if __name__ in ("__main__", "__mp_main__"):
    install(TokenTeaCache)

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

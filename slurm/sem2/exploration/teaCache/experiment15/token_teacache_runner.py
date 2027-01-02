"""Experiment 15: accumulate adjacent-step relative velocity changes per token."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment7.token_teacache_runner import BRANCHES, TokenTeaCache as BaseCache, install


class TokenTeaCache(BaseCache):
    online_recalibration = True
    velocity_estimator = "accumulated_relative_l1_rolling_reference"

    def __init__(self, steps: int, out_dir: Path) -> None:
        super().__init__(steps, out_dir)
        if not 2 <= self.sens_start_step <= self.warmup_steps <= steps:
            raise ValueError("Expected 2 <= sens_start_step <= warmup_steps <= steps")
        self.last_projection = {}
        self.relative_path = {}
        self.warmup_path = {}
        self.warmup_delta = 0.0

    def _commit(self) -> None:
        step = self.t + 1
        calibrating = self.sens_start_step <= step <= self.warmup_steps
        if calibrating:
            self.warmup_delta += self.delta_t

        for b in BRANCHES:
            current = self.pending[b]["out"].detach()
            if b in self.last_projection:
                previous = self.last_projection[b].float()
                scale = previous.abs().mean(dim=-1).clamp_min(self.eps)
                change = (current.float() - previous).abs().mean(dim=-1) / scale
                self.relative_path[b].add_(change)
                if calibrating:
                    self.warmup_path[b].add_(change)
            else:
                self.relative_path[b] = current.new_zeros(current.shape[:-1], dtype=torch.float32)
                self.warmup_path[b] = torch.zeros_like(self.relative_path[b])
            # Advance even on skips. The output head still projects every token.
            self.last_projection[b] = current.clone()

        # The parent samples before resetting delta_since_prev_full. Keep the
        # online interval open across a skipped final warmup step.
        super()._commit()
        if self.mode == "full":
            for path in self.relative_path.values():
                path.zero_()

    def _relative_velocity(self, branch: str) -> torch.Tensor:
        # Each contribution was already normalized by the preceding projection.
        return self.relative_path[branch]

    def _finalize_sensitivity(self) -> None:
        # As in experiment 14, replace full-pair samples with one warmup interval.
        self.sens_sample_steps.clear()
        self.sens_sample_prev_steps.clear()
        self.sens_sample_deltas.clear()
        for b in BRANCHES:
            self.sens_samples[b].clear()

        if math.isfinite(self.warmup_delta) and self.warmup_delta > self.eps:
            for b in BRANCHES:
                sample = self.warmup_path[b].squeeze(0) / (self.warmup_delta + self.eps)
                self.sens_samples[b].append(sample)
            self.sens_sample_prev_steps.append(self.sens_start_step - 1)
            self.sens_sample_steps.append(self.warmup_steps)
            self.sens_sample_deltas.append(self.warmup_delta)

        super()._finalize_sensitivity()
        self.warmup_path.clear()


if __name__ in ("__main__", "__mp_main__"):
    install(TokenTeaCache)

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

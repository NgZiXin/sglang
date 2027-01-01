"""Experiment 9: accumulated velocity with fixed warmup sensitivity."""

import sys
from pathlib import Path

# Support direct execution by Slurm and worker processes spawned by SGLang.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from experiment7.token_teacache_runner import BRANCHES, TokenTeaCache as BaseCache, install


class TokenTeaCache(BaseCache):
    online_recalibration = False
    velocity_estimator = "accumulated_l1_fixed_reference"

    def __init__(self, steps: int, out_dir: Path) -> None:
        super().__init__(steps, out_dir)
        self.last_projection: dict[str, torch.Tensor] = {}
        self.velocity_path: dict[str, torch.Tensor] = {}

    def _commit(self) -> None:
        # The output head projects all tokens, including those using cached residuals.
        # Keep consecutive projections separate from prev_v (compute-only telemetry).
        tracking = self.phase == "warmup" or self.online_recalibration
        if tracking:
            for b in BRANCHES:
                current = self.pending[b]["out"]
                if b in self.last_projection:
                    change = (current.float() - self.last_projection[b].float()).abs()
                    self.velocity_path[b].add_(change.mean(dim=-1))
                else:
                    self.velocity_path[b] = current.new_zeros(
                        current.shape[:-1], dtype=torch.float32
                    )
                self.last_projection[b] = current.detach().clone()

        # Sample before resetting. A skipped final warmup step does not end an interval.
        super()._commit()
        if not self.online_recalibration and self.t == self.warmup_steps:
            self.velocity_path.clear()
            self.last_projection.clear()
        elif tracking and self.mode == "full":
            for path in self.velocity_path.values():
                path.zero_()

    def _relative_velocity(self, branch: str) -> torch.Tensor:
        reference = self.prev_full_v[branch]
        assert reference is not None
        scale = reference.float().abs().mean(dim=-1).clamp_min(self.eps)
        return self.velocity_path[branch] / scale


if __name__ in ("__main__", "__mp_main__"):
    install(TokenTeaCache)

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

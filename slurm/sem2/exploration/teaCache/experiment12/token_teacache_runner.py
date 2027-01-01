"""Experiment 12: per-token maximum over the last three valid recomputations."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment11.token_teacache_runner import TokenTeaCache as PerTokenCache, install


class TokenTeaCache(PerTokenCache):
    def _init_recalibration(self) -> None:
        self.previous = None
        self.second_previous = None

    def _recalibration_config(self) -> dict:
        return {"recalibration": "per_token_max", "recalibration_window": 3}

    def _updated_sensitivity(
        self, estimate: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        # Warmup initializes s_raw but does not enter the selective-phase window.
        if self.previous is None:
            self.previous = torch.full_like(estimate, -torch.inf)
            self.second_previous = torch.full_like(estimate, -torch.inf)

        # Store individual estimates so an old maximum expires on the fourth sample.
        peak = torch.maximum(estimate, torch.maximum(self.previous, self.second_previous))
        self.second_previous = torch.where(valid, self.previous, self.second_previous)
        self.previous = torch.where(valid, estimate, self.previous)
        return torch.where(valid, peak, self.s_raw)


if __name__ in ("__main__", "__mp_main__"):
    install(TokenTeaCache)

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

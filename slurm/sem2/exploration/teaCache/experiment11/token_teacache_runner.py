"""Experiment 11: accumulated velocity since each token's last recomputation."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment7.token_teacache_runner import BRANCHES
from experiment10.token_teacache_runner import TokenTeaCache as FullRefreshCache, install


class TokenTeaCache(FullRefreshCache):
    velocity_estimator = "accumulated_l1_per_token_reference"

    def _commit(self) -> None:
        selective = self.phase == "selective"
        if selective and math.isfinite(self.delta_t):
            self.token_delta.add_(self.delta_t)

        # Experiment 9 accumulates consecutive projections even on skips.
        # Full passes invoke _recalibrate_sensitivity before resetting all paths.
        super()._commit()

        if not selective:
            if self.t == self.warmup_steps:
                # Warmup may end on a skip. Preserve the unfinished interval.
                assert self.prev_full_step is not None
                self.token_delta = torch.full_like(self.E, self.delta_since_prev_full)
                self.token_step = torch.full_like(
                    self.E, self.prev_full_step, dtype=torch.int32
                )
        elif self.mode == "full":
            self.token_delta.zero_()
            self.token_step.fill_(self.t)
        elif self.mode == "partial":
            self._recalibrate_sensitivity(self.t)
            # Reuse the inherited reference buffers as per-token anchors.
            # last_projection survives the parent's pending.clear().
            ids = self.ids
            for b in BRANCHES:
                self.prev_full_v[b][:, ids] = self.last_projection[b][:, ids]
                self.velocity_path[b][:, ids] = 0
            self.token_delta[ids] = 0
            self.token_step[ids] = self.t

    def _updated_sensitivity(
        self, estimate: torch.Tensor, valid: torch.Tensor
    ) -> torch.Tensor:
        blended = self.recalib_alpha * estimate + (1 - self.recalib_alpha) * self.s_raw
        return torch.where(valid, blended, self.s_raw)

    def _recalibrate_sensitivity(self, step: int) -> None:
        # A zero-delta recomputation still starts a new interval.
        valid = self.token_delta > self.eps
        if self.ids is not None:
            active = torch.zeros_like(valid)
            active[self.ids] = True
            valid &= active
        if not valid.any().item():
            return

        estimates = {
            b: self._relative_velocity(b).squeeze(0) / (self.token_delta + self.eps)
            for b in BRANCHES
        }
        estimate, _ = self._combine_branch_sensitivity(estimates)
        raw = self._updated_sensitivity(estimate, valid)
        self.s_raw = raw
        self.s = raw.clamp(min=self.s_min, max=self.s_max)

        # [event, token] in sensitivity.npz. Step 0 marks an unsampled token.
        self.recalib_steps.append(step)
        self.recalib_prev_steps.append(self.token_step.masked_fill(~valid, 0).cpu().numpy())
        self.recalib_deltas.append(self.token_delta.masked_fill(~valid, 0).cpu().numpy())
        self.recalib_s_raw_history.append(raw.cpu().numpy())
        self.recalib_s_clamped_history.append(self.s.cpu().numpy())


if __name__ in ("__main__", "__mp_main__"):
    install(TokenTeaCache)

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

"""Experiment 13: accumulate changes in CFG-guided velocity between full passes."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment10.token_teacache_runner import TokenTeaCache as Experiment10, install


class TokenTeaCache(Experiment10):
    velocity_estimator = "accumulated_l1_cfg_velocity_fixed_reference"

    def __init__(self, steps: int, out_dir: Path) -> None:
        super().__init__(steps, out_dir)
        self.sens_combine = "cfg_velocity"
        self.last_guided = None
        self.reference_scale = None
        self.warmup_changes = {}

    def _commit(self) -> None:
        # Combine signed projections before reducing over channels. Keep the
        # original branch outputs intact for experiment 10's diagnostic arrays.
        cond = self.pending["cond"]["out"].float()
        uncond = self.pending["uncond"]["out"].float()
        guided = uncond + self.guidance_scale * (cond - uncond)
        if self.last_guided is None:
            self.guided_path = torch.zeros_like(guided[0, :, 0])
        else:
            self.guided_path.add_((guided - self.last_guided).abs().mean(dim=-1)[0])
        self.last_guided = guided

        full = self.mode == "full"
        if full and self.phase == "warmup" and self.reference_scale is not None:
            self.warmup_changes[self.t + 1] = self.guided_path / self.reference_scale

        # Parent selects valid pairs, applies alpha and clamping, and saves maps.
        # It calls _combine_branch_sensitivity before the full-pass reset.
        super()._commit()
        if full:
            self.reference_scale = guided[0].abs().mean(dim=-1).clamp_min(self.eps)
            self.guided_path.zero_()
        if self.t == self.warmup_steps:
            self.warmup_changes.clear()

    def _combine_branch_sensitivity(self, branch_raw):
        # Branch sensitivities are diagnostic only. Use exactly the valid
        # warmup intervals selected by the parent, including skipped steps.
        if self.phase == "warmup":
            samples = [
                self.warmup_changes[step] / (delta + self.eps)
                for step, delta in zip(self.sens_sample_steps, self.sens_sample_deltas)
            ]
            raw = torch.stack(samples).mean(0) if samples else torch.ones_like(self.guided_path)
        else:
            raw = self.guided_path / self.reference_scale / (self.delta_since_prev_full + self.eps)
        return raw, f"cfg_velocity(w={self.guidance_scale:g})"


if __name__ in ("__main__", "__mp_main__"):
    install(TokenTeaCache)

if __name__ == "__main__":
    from sglang.cli.main import main

    main()

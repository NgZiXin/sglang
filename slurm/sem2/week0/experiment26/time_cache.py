"""Individual historical CFG decisions with Wan's timestep-dependent threshold."""
import csv
import math
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "experiment4"))
from token_cache import TokenCache

WARMUP, TAIL, STEPS = 4, 2, 50
# One lambda per exponent, matched across the three seed-42 dense replays.
SCALES = {0.5: 0.023, 1.0: 0.0047958}


class TimeCache(TokenCache):
    def __init__(self, sigmas, timesteps, alpha=0.5):
        if alpha not in SCALES:
            raise ValueError("Expected alpha 0.5 or 1")
        self.alpha = alpha
        self.lambda_value = SCALES[alpha]
        # The shared engine requires an integer age guard. STEPS is unreachable
        # after the warmup, so only the score determines adaptive refreshes.
        super().__init__("cfg_sigma", sigmas, STEPS, threshold=0., max_age=STEPS,
                         warmup=WARMUP, tail=TAIL, guidance=6.)
        with Path(__file__).with_name("schedule.txt").open() as f:
            rows = list(csv.DictReader(f))
        grid = torch.as_tensor(timesteps).flatten().tolist()
        if (grid != [int(r["timestep"]) for r in rows] or
                [int(r["step"]) for r in rows] != list(range(1, STEPS+1))):
            raise ValueError("Use Wan 2.1 1.3B, 50 steps, shift 8")
        # The last polynomial value is negative. Forced steps need no threshold.
        self.thresholds = [None] * STEPS
        for t in range(WARMUP, STEPS-TAIL):
            p = float(rows[t]["e_poly"])
            if not math.isfinite(p) or p <= 0:
                raise ValueError(f"Invalid polynomial at step {t+1}")
            self.thresholds[t] = self.lambda_value / (p ** self.alpha)
        self.selected = []
        self.priorities = []

    def select(self, x):
        threshold = self.thresholds[self.t]
        self.threshold = threshold if threshold is not None else 0.
        super().select(x)
        self.rows[-1]["threshold"] = threshold
        self.selected.append(self.ids)
        # Save scores before either branch commits the new residuals.
        self.priorities.append(self.rate * self.elapsed if threshold is not None else None)

    def masks(self):
        """Build the actual masks after denoising to avoid per-step CPU transfers."""
        if len(self.selected) != self.steps:
            raise RuntimeError("Incomplete selection history")
        masks = torch.ones((self.steps, self.n), device=self.last.device, dtype=torch.bool)
        for row, ids in zip(masks, self.selected):
            if ids is not None:
                row.zero_().index_fill_(0, ids, True)
        return masks.cpu().numpy()

    def priority_maps(self):
        empty = torch.zeros_like(self.rate)
        return torch.stack([p if p is not None else empty for p in self.priorities])

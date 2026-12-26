"""Experiment 7. Reuse Experiment 5's Wan hooks and residual/KV cache."""
from pathlib import Path
import sys


sys.path.append(str(Path(__file__).resolve().parents[1] / "experiment5"))
from f4_cache import F4Cache, FRONT, distance

# Maximum age, periodic interval after warmup, spatial tile side.
POLICIES = {
    "control": (10, 0, 1),
    "age2": (2, 0, 1),
    "age4": (4, 0, 1),
    "periodic5": (10, 5, 1),
    "spatial2x2": (10, 0, 2),
}


def group_mask(mask, grid, side):
    frames, height, width = grid
    tiles = mask.reshape(frames, height // side, side, width // side, side)
    return tiles.any(dim=(2, 4), keepdim=True).expand_as(tiles).reshape(-1)


class CoherenceCache(F4Cache):
    def __init__(self, mode, steps, threshold, grid, warmup=8, tail=2):
        age, self.period, self.side = POLICIES[mode]
        super().__init__("f4_relative", steps, threshold, age, warmup, tail)
        self.grid = grid
        f, h, w = grid
        if min(grid) < 1 or h % self.side or w % self.side:
            raise ValueError("Invalid tile dimensions")
        self.positions = f*h*w

    def select(self, front):
        if front.shape[1] != self.positions:
            raise ValueError("Wan grid mismatch")
        step = self.t + 1
        adaptive = self.warmup < step <= self.steps-self.tail
        periodic = bool(adaptive and self.period and (step-self.warmup) % self.period == 0)
        if not adaptive or (not periodic and self.side == 1):
            super().select(front)
        else:
            # The inherited merge updates ages and counts after both CFG branches.
            self.ids = None
            if not periodic:
                mask = (distance(self.mode, front, self.ref) > self.threshold) | (
                    self.t - self.last >= self.max_age)
                ids = group_mask(mask, self.grid, self.side).nonzero().flatten()
                if ids.numel() < self.n:
                    self.ids = ids
            self.work = self.ids  # full or a multiple of the tile area
            self.active = self.n if self.ids is None else self.ids.numel()
            if self.ids is None:
                self.ref.copy_(front)
            elif self.active:
                self.ref.index_copy_(1, self.ids, front.index_select(1, self.ids))
            self.rows.append(dict(step=step, active=self.active, tokens=self.n,
                                  fraction=self.active/self.n, forced=int(periodic), padding=0))
        self.rows[-1]["periodic"] = int(periodic)

"""Full-refresh decisions from the proposed mask, before either CFG branch runs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment26"))
from time_cache import STEPS, TimeCache

POLICIES = {"age_0.5": .5, "age_0.75": .75, "age_1": 1., "periodic_4": None}


class AgeCache(TimeCache):
    def __init__(self, sigmas, timesteps, policy):
        super().__init__(sigmas, timesteps, alpha=0.5)
        self.policy = policy
        self.limit = POLICIES[policy]

    def select(self, x):
        super().select(x)
        row = self.rows[-1]
        proposed_age = 0.
        override = False
        if self.ids is not None:
            # Age is t minus the last real refresh. Proposed active positions
            # have age zero. The denominator includes every video token.
            proposed_age = self.age.index_fill(0, self.ids, 0).sum().item() / self.n
            if self.limit is None:
                override = (row["step"] - self.warmup) % 4 == 0
            else:
                override = proposed_age > self.limit
        row.update(proposed_fraction=row["fraction"], proposed_age=proposed_age,
                   proposed_promoted=row["promoted"], override=int(override),
                   actual_age=0. if override else proposed_age)
        if override:
            # The shared engine executes all layers, then commits both branches.
            self.active, self.ids = self.n, None
            self.selected[-1] = None
            row.update(active=self.n, fraction=1., promoted=0)

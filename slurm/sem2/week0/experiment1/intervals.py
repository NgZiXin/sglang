"""First threshold crossings from dense trajectories. No predictor is fitted."""
import argparse
import csv
from pathlib import Path

import numpy as np

DEFAULTS = (.05, .1, .2, .3, .5)


def first_crossing(errors, threshold):
    """Return consecutive safe reuses, capped at the observation horizon."""
    above = errors > threshold
    return np.where(above.any(axis=0), above.argmax(axis=0), len(errors))


def compare(x, y, horizon):
    """Count strict reversals of token ordering, excluding ties at either anchor."""
    size = horizon + 1
    joint = np.bincount(x * size + y, minlength=size**2).reshape(size, size)
    joint = joint.astype(np.float64)
    # For each cell, count partners with strictly greater x and smaller/larger y.
    greater = joint.sum(0) - joint.cumsum(0)
    lower = greater.cumsum(1) - greater
    higher = greater.sum(1, keepdims=True) - greater.cumsum(1)
    flips = (joint * lower).sum()
    comparable = flips + (joint * higher).sum()

    def centered(counts):
        return counts.cumsum() - (counts + counts.sum()) / 2

    a, b = centered(joint.sum(1)), centered(joint.sum(0))
    denom = np.sqrt((joint * a[:, None]**2).sum() * (joint * b**2).sum())
    rho = (joint * a[:, None] * b).sum() / denom if denom else np.nan
    return dict(changed=np.mean(x != y), change_ge2=np.mean(abs(x-y) >= 2),
                spearman=rho, strict_pairs=int(comparable), reversals=int(flips),
                comparable_share=comparable / (len(x)*(len(x)-1)/2),
                reversal_rate=flips/comparable if comparable else np.nan)


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(x):
    x = np.asarray(x)
    return x[np.isfinite(x)].mean() if np.isfinite(x).any() else np.nan


class Study:
    def __init__(self, steps, horizon=10, thresholds=DEFAULTS):
        self.steps, self.horizon = steps, horizon
        self.thresholds = tuple(sorted(set(thresholds)))
        if horizon < 1 or steps < horizon + 2 or not self.thresholds or any(
                not np.isfinite(t) or t <= 0 for t in self.thresholds):
            raise ValueError("Need positive tolerances and at least two complete anchors")
        self.maps = {}
        self.spatial = []
        self.tokens = None

    def add(self, anchor, errors):
        # One [age, token] array per anchor, no monotonicity assumption.
        if self.tokens is None:
            self.tokens = errors.shape[-1]
        if (errors.shape != (self.horizon, self.tokens) or self.tokens < 2
                or not np.isfinite(errors).all() or (errors < 0).any()):
            raise ValueError(f"Invalid residual errors for {anchor=}")
        for tau in self.thresholds:
            safe = first_crossing(errors, tau)
            history = self.maps.setdefault(tau, [])
            if anchor != len(history) + 1:
                raise ValueError(f"Out-of-order anchor {anchor}")
            history.append(safe)
            counts = np.bincount(safe, minlength=self.horizon+1)
            q10, q50, q90 = np.quantile(safe, [.1, .5, .9], method="inverted_cdf")
            n = self.tokens
            different = 1 - (counts * (counts-1)).sum() / (n*(n-1))
            self.spatial.append(dict(mode="residual", threshold=tau, anchor=anchor, tokens=n,
                p10_safe=q10, median_safe=q50, p90_safe=q90, mean_safe=safe.mean(),
                different_pair_share=different, censored=counts[-1]/n,
                **{f"first_at_{i+1}": int(c) for i, c in enumerate(counts[:-1])},
                no_crossing=int(counts[-1])))

    def finish(self, folder):
        folder.mkdir(exist_ok=True, parents=True)
        pairs, summary, distances = [], [], []
        for tau, maps in self.maps.items():
            if len(maps) != self.steps - self.horizon:
                raise ValueError("Incomplete trajectory")
            meta = dict(mode="residual", threshold=tau)
            spatial = [r for r in self.spatial if r["threshold"] == tau]
            for d in range(1, len(maps)):
                group = []
                for i in range(len(maps)-d):
                    row = dict(**meta, anchor_a=i+1, anchor_b=i+1+d, distance=d,
                               **compare(maps[i], maps[i+d], self.horizon))
                    pairs.append(row)
                    group.append(row)
                total = sum(r["strict_pairs"] for r in group)
                rev = sum(r["reversals"] for r in group)
                distances.append(dict(**meta, distance=d, pairs=len(group),
                    **{k: finite_mean([r[k] for r in group]) for k in
                       ("changed", "change_ge2", "spearman", "comparable_share")},
                    reversal_rate=rev/total if total else np.nan))
            span = np.ptp(np.stack(maps), axis=0)
            summary.append(dict(**meta, anchors=len(maps), tokens=self.tokens,
                horizon=self.horizon, mean_safe=np.mean([r["mean_safe"] for r in spatial]),
                immediate=np.mean([r["first_at_1"]/self.tokens for r in spatial]),
                censored=np.mean([r["censored"] for r in spatial]),
                different_pair_share=np.mean([r["different_pair_share"] for r in spatial]),
                mean_p90_minus_p10=np.mean([r["p90_safe"]-r["p10_safe"] for r in spatial]),
                token_span_ge2=np.mean(span >= 2)))
        save(folder / "anchors.csv", self.spatial)
        save(folder / "pairs.csv", pairs)
        save(folder / "distance.csv", distances)
        save(folder / "summary.csv", summary)


def legacy(source, out, steps=50, horizon=10, thresholds=DEFAULTS):
    study = Study(steps, horizon, thresholds)
    for anchor in range(1, steps-horizon+1):
        errors = []
        for age in range(1, horizon+1):
            path = source / f"step_{anchor+age:03}_lag_{age}.npz"
            with np.load(path) as f:
                if "fronts" in f:
                    raise ValueError("Expected full-stack historical capture")
                errors.append(f["cfg_mae"])
        study.add(anchor, np.stack(errors))
    study.finish(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--thresholds", nargs="+", type=float, default=DEFAULTS)
    a = p.parse_args()
    legacy(a.source, a.out, a.steps, a.horizon, a.thresholds)

"""Analyze ranks within each denoising step. Requires only NumPy."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def ranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts + 1) / 2)[inverse]


def top_weights(r, k):
    # Expected membership under uniform tie breaking at the cutoff.
    cutoff = np.partition(r, -k)[-k]
    w = (r > cutoff).astype(float)
    tied = r == cutoff
    w[tied] = (k - w.sum()) / tied.sum()
    return w


def spatial_lift(w, grid):
    video = w.reshape(grid)
    pairs = [np.mean(video[:, 1:] * video[:, :-1]),
             np.mean(video[:, :, 1:] * video[:, :, :-1])]
    return np.mean(pairs) / w.mean() ** 2


def evaluate(x, y, fraction, grid, previous=None):
    rx, ry = ranks(x), ranks(y)
    k = max(1, round(fraction * x.size))
    active, oracle = top_weights(rx, k), top_weights(ry, k)
    rho = np.corrcoef(rx, ry)[0, 1] if rx.std() and ry.std() else np.nan
    total = y.sum(dtype=float)
    metrics = dict(
        spearman=rho,
        recall=(active * oracle).sum() / k,
        random_recall=k / x.size,
        error_removed=(active * y).sum() / total if total else np.nan,
        oracle_removed=(oracle * y).sum() / total if total else np.nan,
        neighbor_lift=spatial_lift(active, grid),
        mask_overlap=(active * previous).sum() / k if previous is not None else np.nan,
    )
    return metrics, active


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(folder, steps, grid):
    rows, groups, prev = [], defaultdict(list), {}
    for lag in (1, 4):
        for step in range(lag + 1, steps + 1):
            with np.load(folder / f"step_{step:03}_lag_{lag}.npz") as data:
                d = dict(data)
            if any(x.shape != (np.prod(grid),) or not np.isfinite(x).all()
                   for x in d.values()):
                raise ValueError(f"Invalid token data at {step=} {lag=}")
            for branch in ("cond", "uncond", "cfg"):
                src = "cond" if branch == "cfg" else branch
                targets = ["mae"] if branch == "cfg" else ["mae", "residual_rel"]
                for signal in ("mod", "raw"):
                    x = d[f"{src}_{signal}"]
                    for target in targets:
                        y = d[f"{branch}_{target}"]
                        for fraction in (0.1, 0.25, 0.5):
                            meta = dict(lag=lag, branch=branch, signal=signal,
                                        target=target, refresh=fraction)
                            key = tuple(meta.values())
                            metrics, prev[key] = evaluate(x, y, fraction, grid, prev.get(key))
                            row = dict(**meta, mean_signal=x.mean(), mean_target=y.mean(),
                                       **metrics)
                            groups[key].append(row)
                            rows.append(dict(step=step, **row))
    summary = []
    for group in groups.values():
        row = group[0].copy()
        for name in list(row)[5:]:
            values = np.array([r[name] for r in group])
            row[name] = np.nanmean(values) if np.isfinite(values).any() else np.nan
        row["valid_rho_steps"] = sum(np.isfinite(r["spearman"]) for r in group)
        summary.append(row)
        if row["branch"] == "cfg" and row["refresh"] == 0.25:
            print("lag={lag} {signal} CFG: rho={spearman:.3f}, recall={recall:.1%}, "
                  "error removed={error_removed:.1%} (random 25%, oracle "
                  "{oracle_removed:.1%})".format(**row))
    write(folder / "steps.csv", rows)
    write(folder / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--grid", type=int, nargs=3, default=(21, 30, 52))
    args = parser.parse_args()
    analyze(args.folder, args.steps, args.grid)

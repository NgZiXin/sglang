"""Causal token ranking on dense Wan captures, including legacy lag 1/4 runs."""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import ranks, top_weights, write


def read(folder, step, lag, absolute):
    with np.load(folder / f"step_{step:03}_lag_{lag}.npz") as f:
        names = ["cfg_mae", "cond_raw", "cond_residual_rel"]
        if absolute:
            names.append("cond_residual_abs")
        data = {key: f[key] for key in names}
    for x in data.values():
        if x.ndim != 1 or not x.size or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f"Bad map at step {step}, lag {lag}")
    return data


def predictors(past, raw):
    # Average ranks put different units on equal footing without fitting on targets.
    x = ranks(raw)
    yield "input", x
    for key in ("cfg_mae", "cond_residual_rel", "cond_residual_abs"):
        if key in past:
            r = ranks(past[key])
            yield key, r
            yield key + "+input", ranks(r + x)


def score(past, now, fraction):
    y = now["cfg_mae"]
    if any(x.shape != y.shape for x in [*past.values(), now["cond_raw"]]):
        raise ValueError("Mismatched token grids")
    ry = ranks(y)
    k = max(1, round(y.size * fraction))
    ideal = top_weights(ry, k)
    total = y.sum(dtype=float)
    ceiling = (ideal * y).sum() / total if total else np.nan
    for name, rx in predictors(past, now["cond_raw"]):
        w = top_weights(rx, k)
        rho = np.corrcoef(rx, ry)[0, 1] if rx.std() and ry.std() else np.nan
        yield dict(signal=name, spearman=rho, recall=(w * ideal).sum() / k,
                   error_removed=(w * y).sum() / total if total else np.nan,
                   oracle_removed=ceiling, random=k / y.size)


def experiment(folder, steps, lags, gaps, fraction, absolute, matched):
    # Full steps at a-gap and a. Forecast reuse of R[a] at a+lag.
    first = 1 + (max(gaps) if matched else min(gaps))
    for anchor in range(first, steps - min(lags) + 1):
        history = {g: read(folder, anchor, g, absolute) for g in gaps if anchor > g}
        for lag in lags:
            if anchor + lag > steps:
                continue
            now = read(folder, anchor + lag, lag, absolute)
            for gap, past in history.items():
                for metrics in score(past, now, fraction):
                    yield dict(anchor=anchor, step=anchor + lag, lag=lag, gap=gap,
                               fraction=fraction, **metrics)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = (row["lag"], row["gap"], row["fraction"], row["signal"])
        groups[key].append(row)
    for (lag, gap, fraction, signal), items in sorted(groups.items()):
        out = dict(lag=lag, gap=gap, fraction=fraction, signal=signal, steps=len(items))
        for field in ("spearman", "recall", "error_removed", "oracle_removed", "random"):
            values = np.array([item[field] for item in items])
            valid = np.isfinite(values)
            out[field] = values[valid].mean() if valid.any() else np.nan
            if field == "spearman":
                out["valid_rho"] = int(valid.sum())
        yield out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--lags", nargs="+", type=int)
    p.add_argument("--gaps", nargs="+", type=int)
    p.add_argument("--fraction", type=float, default=0.10)
    p.add_argument("--require-abs", action="store_true")
    p.add_argument("--matched", action="store_true", help="same anchors across gaps")
    args = p.parse_args()
    available = sorted(int(f.stem.split("_")[-1]) for f in
                       args.folder.glob(f"step_{args.steps:03}_lag_*.npz"))
    lags = sorted(set(args.lags or available))
    gaps = sorted(set(args.gaps or [g for g in (1, 4, 8) if g in available]))
    if not lags or not gaps or not 0 < args.fraction < 1:
        p.error("Check captures, step count, gaps and fraction")
    if min(lags + gaps) < 1 or max(lags) + max(gaps) >= args.steps:
        p.error("Need positive lags and gaps with steps > max lag + max gap")
    for lag in set(lags + gaps):
        for t in range(lag + 1, args.steps + 1):
            path = args.folder / f"step_{t:03}_lag_{lag}.npz"
            if not path.is_file():
                p.error(f"Missing capture {path}")
    with np.load(path) as f:
        absolute = "cond_residual_abs" in f
    if not absolute:
        if args.require_abs:
            p.error("Missing absolute residuals")
        print("Legacy capture: omitting absolute residual predictors.")
    rows = list(experiment(args.folder, args.steps, lags, gaps, args.fraction,
                           absolute, args.matched))
    summary = list(summarize(rows))
    out = args.out or args.folder / "history"
    out.mkdir(exist_ok=True, parents=True)
    write(out / "steps.csv", rows)
    write(out / "summary.csv", summary)
    print("Best mean Spearman per (lag, gap), with recall at", args.fraction)
    for lag in lags:
        for gap in gaps:
            choices = [s for s in summary if s["lag"] == lag and s["gap"] == gap]
            best = max(choices, key=lambda s: np.nan_to_num(s["spearman"], nan=-2))
            print("{lag:2} {gap:2} {signal:25} {spearman:.3f} {recall:.1%}".format(**best))
    print(out)


if __name__ == "__main__":
    main()

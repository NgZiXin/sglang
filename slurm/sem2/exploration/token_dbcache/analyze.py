"""Offline comparisons of token rankings. NumPy only."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from settings import FRONTS, GAPS, LAGS


def ranks(x):
    _, index, count = np.unique(x, return_inverse=True, return_counts=True)
    return (count.cumsum() - (count + 1) / 2)[index]


def top(r, k):
    cutoff = np.partition(r, -k)[-k]
    w = (r > cutoff).astype(float)
    ties = r == cutoff
    w[ties] = (k - w.sum()) / ties.sum()
    return w


def normalize(r):
    d = r - r.mean()
    norm = np.sqrt((d*d).sum())
    return d / norm if norm else np.full_like(d, np.nan)


def read(folder, step, lag, back):
    path = folder / f"step_{step:03}_lag_{lag}.npz"
    with np.load(path) as data:
        if int(data["back"]) != back or not np.array_equal(data["fronts"], FRONTS):
            raise ValueError(f"Inconsistent boundaries at {path}")
        arrays = {k: data[k] for k in ("front_abs", "front_rel", "middle_abs",
                                       "middle_rel", "cfg_mae")}
    return split_maps(arrays, path)


def split_maps(arrays, path):
    shape = arrays["cfg_mae"].shape
    if len(shape) != 2 or shape[0] != len(FRONTS) or not shape[1]:
        raise ValueError(f"Invalid dimensions {shape} at {path}")
    for k, x in arrays.items():
        if x.shape != shape or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f"Invalid {k} at {path}")
    return [{k: x[i] for k, x in arrays.items()} for i in range(len(FRONTS))]


def scores(now, past, fraction):
    # The current middle and output maps appear only as evaluation targets.
    fresh = {k: ranks(now[k]) for k in ("front_abs", "front_rel")}
    history = {"past_" + k: ranks(past[k]) for k in ("middle_abs", "middle_rel", "cfg_mae")}
    signals = {**history, **fresh}
    for name, x in fresh.items():
        for baseline, h in history.items():
            signals[name + "+" + baseline] = ranks(x + h)
    size = now["cfg_mae"].size
    k = max(1, round(size * fraction))
    estimates = {name: (normalize(r), top(r, k)) for name, r in signals.items()}
    for target in ("cfg_mae", "middle_abs"):
        y = now[target]
        ry = ranks(y)
        z = normalize(ry)
        oracle = top(ry, k)
        total = y.sum(dtype=float)
        maximum = (oracle * y).sum() / total if total else np.nan
        values = {}
        for name, (rx, w) in estimates.items():
            values[name] = dict(spearman=(rx * z).sum(), recall=(w * oracle).sum() / k,
                                error_share=(w * y).sum() / total if total else np.nan)
        for name, v in values.items():
            ref = name.split("+")[1] if "+" in name else "past_cfg_mae"
            diff = {"delta_" + key: val - values[ref][key] for key, val in v.items()}
            yield dict(target=target, signal=name, reference=ref, random=k/size,
                       mean_error=float(y.mean()), oracle_share=maximum, **v, **diff)


def experiment(folder, steps, fraction, matched):
    back = int((folder / "back.txt").read_text())
    # Use the same anchors across all gap and lag combinations by default.
    bound = max if matched else min
    start, stop = bound(GAPS), bound(LAGS)
    for a in range(start + 1, steps - stop + 1):
        yield from anchor_scores(a, steps, back, fraction,
                                 lambda t, lag: read(folder, t, lag, back))


def anchor_scores(a, steps, back, fraction, load):
    histories = {g: load(a, g) for g in GAPS if a > g}
    for lag in LAGS:
        if a + lag > steps:
            continue
        current = load(a + lag, lag)
        for gap, past in histories.items():
            for n, now, old in zip(FRONTS, current, past, strict=True):
                if now["cfg_mae"].shape != old["cfg_mae"].shape:
                    raise ValueError("Mismatched token grids")
                for m in scores(now, old, fraction):
                    yield dict(anchor=a, step=a+lag, front=n, back=back, gap=gap,
                               lag=lag, fraction=fraction, **m)


class OnlineAnalysis:
    """Score each matched anchor as soon as all future horizons are available."""
    def __init__(self, folder, back, steps):
        self.out = folder / "analysis"
        self.back = back
        self.steps = steps
        self.window = {}
        self.rows = []

    def add(self, step, maps):
        if step <= max(GAPS):
            return
        self.window[step] = {lag: split_maps(data, (step, lag))
                             for lag, data in maps.items()}
        a = step - max(LAGS)
        if a <= max(GAPS):
            return
        self.rows.extend(anchor_scores(a, self.steps, self.back, .1,
                                       lambda t, lag: self.window[t][lag]))
        del self.window[a]
        if step == self.steps:
            report(self.rows, self.out)
            self.window.clear()
            self.rows.clear()


def summarize(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    for key, items in sorted(groups.items()):
        result = dict(zip(keys, key))
        result["samples"] = len(items)
        for name in ("random", "mean_error", "oracle_share", "spearman", "recall",
                     "error_share", "delta_spearman", "delta_recall", "delta_error_share"):
            vs = np.array([r[name] for r in items])
            valid = np.isfinite(vs)
            result[name] = vs[valid].mean() if valid.any() else np.nan
            if name == "spearman":
                result["valid_rho"] = int(valid.sum())
        yield result


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--fraction", type=float, default=.1)
    p.add_argument("--all-anchors", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.steps <= max(GAPS) + max(LAGS) or not 0 < args.fraction < 1:
        p.error("Need steps > max gap + max lag and fraction between 0 and 1")
    rows = list(experiment(args.folder, args.steps, args.fraction, not args.all_anchors))
    report(rows, args.out or args.folder / "analysis")


def report(rows, out):
    keys = ["front", "back", "fraction", "target", "signal", "reference"]
    out.mkdir(parents=True, exist_ok=True)
    write(out / "steps.csv", rows)
    write(out / "summary.csv", list(summarize(rows, keys + ["lag", "gap"])))
    overall = list(summarize(rows, keys))
    write(out / "overall.csv", overall)
    for r in overall:
        if r["target"] == "cfg_mae" and r["signal"] in (
            "past_cfg_mae", "front_abs", "front_rel",
            "front_abs+past_cfg_mae", "front_rel+past_cfg_mae"
        ):
            print("F{front}B{back} {signal:25} rho={spearman:.3f} "
                  "recall={recall:.1%} vs past CFG={delta_recall:+.1%} "
                  "error share={error_share:.1%}".format(**r))


if __name__ == "__main__":
    main()

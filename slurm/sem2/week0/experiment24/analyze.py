"""Compare token signals within each step. Positive rho means higher change."""
import csv
import sys
from pathlib import Path

import numpy as np

TARGETS = ("velocity_change", "velocity_relative", "cfg_mae")
SIGNALS = ("raw_relative", "mod_relative", "raw_turn", "mod_turn", "raw_second", "mod_second")


def rank(x):
    order = np.argsort(x, kind="stable")
    cuts = np.r_[0, np.flatnonzero(np.diff(x[order])) + 1, len(x)]
    result = np.empty(len(x))
    result[order] = np.repeat((cuts[:-1] + cuts[1:] - 1) / 2, np.diff(cuts))
    return result


def rho(x, y):
    if len(x) < 3:
        return np.nan
    a, b = rank(x), rank(y)
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt((a*a).sum() * (b*b).sum())
    return (a*b).sum() / den if den else np.nan


def mean(values):
    valid = [v for v in values if np.isfinite(v)]
    return float(np.mean(valid)) if valid else np.nan


def grouped(x, y, groups):
    return mean([rho(x[g], y[g]) for g in groups])


def bins(v, n):
    return np.array_split(np.argsort(v, kind="stable"), min(n, max(1, len(v)//10)))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(path):
    with np.load(path) as z:
        if int(z["version"]) != 24 or not np.array_equal(z["step"], np.arange(3, 51)):
            raise ValueError("Expected complete Experiment 24 capture")
        data = {k: z[k] for k in (*SIGNALS, *TARGETS, *("previous_"+k for k in TARGETS))}
    rows = []
    for i in range(48):
        # Common support so every comparison sees the same tokens.
        mask = np.isfinite(data["raw_turn"][i]) & np.isfinite(data["mod_turn"][i])
        d = {k: a[i, mask] for k, a in data.items()}
        for target in TARGETS:
            past, y = d["previous_" + target], d[target]
            hist = bins(past, 20)
            both = [g[h] for g in bins(past, 10) for h in bins(d["mod_relative"][g], 10)]
            for signal in ("history", *SIGNALS):
                x = past if signal == "history" else d[signal]
                rows.append(dict(step=i+3, target=target, signal=signal, tokens=int(mask.sum()),
                                 rho=rho(x, y),
                                 within_history=grouped(x, y, hist) if signal != "history" else np.nan,
                                 within_history_and_mod=grouped(x, y, both)
                                 if signal not in ("history", "mod_relative") else np.nan))
    summary = []
    for phase, lo, hi in (("all", 3, 50), ("early", 3, 10), ("middle", 11, 42), ("late", 43, 50)):
        for target in TARGETS:
            for signal in ("history", *SIGNALS):
                part = [r for r in rows if r["target"] == target and r["signal"] == signal
                        and lo <= r["step"] <= hi]
                result = {k: mean([r[k] for r in part])
                          for k in ("rho", "within_history", "within_history_and_mod")}
                summary.append(dict(phase=phase, target=target, signal=signal, **result))
                if phase == "all":
                    print(target, signal, *(f"{v:.4f}" for v in result.values()))
    write(path.parent / "steps.csv", rows)
    write(path.parent / "summary.csv", summary)
    return summary


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))

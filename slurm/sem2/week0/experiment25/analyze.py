"""Within-step comparisons for Experiment 25."""
import csv
import sys
from pathlib import Path

import numpy as np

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


def plot(path, rows):
    # Standalone SVG avoids extra cluster packages.
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1120" viewBox="0 0 1200 1120">',
           '<rect width="100%" height="100%" fill="white"/>']

    def text(x, y, value, color="#16354a", size=18):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="sans-serif" font-size="{size}">{value}</text>')

    text(32, 42, "Which tokens cross the 0.10 threshold?", size=30)
    series = (("need", "Measured reuse error", "#00765b"), ("signal", "Cached-head change", "#c64e13"),
              ("history", "Previous same-gap error", "#225caa"))
    for i, (_, title, color) in enumerate(series):
        text(45+380*i, 82, title, color, 20)
    for j, lag in enumerate([1, 2, 4, 8]):
        top = 140 + 239*j
        text(32, top-14, f"Gap of {lag} step" + ("s" if lag > 1 else ""))
        for pct in [0, 25, 50, 75, 100]:
            y = top + 1.65*(100-pct)
            text(24, y+6, f"{pct}%", size=15)
            svg.append(f'<path d="M84 {y} h1050" stroke="#dce4ed"/>')
        for t in (1, 10, 20, 30, 40, 50):
            text(78+21*(t-1), top+191, t, size=15)
        for key, _, color in series:
            pts = " ".join(f'{84+21*(r["step"]-1)},{top+165*(1-r[key])}'
                           for r in rows if r["lag"] == lag and np.isfinite(r[key]))
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/>')
    text(475, 1096, "Denoising step")
    path.write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")


def analyze(path):
    with np.load(path) as z:
        if int(z["version"]) != 25:
            raise ValueError("Requires Experiment 25")
        arrays = [z[k] for k in ("step", "lag", "signal", "truth", "history", "fresh_change")]
    rows = []
    for step, lag, score, truth, history, fresh in zip(*arrays):
        valid = np.isfinite(history).all()
        need = truth > .10
        rows.append(dict(step=step, lag=lag, need=need.mean(), signal=(score > .10).mean(),
                         history=(history > .10).mean() if valid else np.nan,
                         signal_rho=rho(score, truth),
                         history_rho=rho(history, truth) if valid else np.nan,
                         within_history=grouped(score, truth, bins(history, 20)) if valid else np.nan,
                         signal_mean=score.mean(), truth_mean=truth.mean(), fresh_mean=fresh.mean(),
                         signal_wrong=((score > .10) != need).mean(),
                         history_wrong=((history > .10) != need).mean() if valid else np.nan))
    summary = []
    for lag in sorted(set(arrays[1])):
        for phase, lo, hi in (("all", 1, 50), ("early", 1, 10), ("middle", 11, 42), ("late", 43, 50)):
            # Compare both methods on exactly the same endpoints.
            part = [r for r in rows if r["lag"] == lag and lo <= r["step"] <= hi
                    and np.isfinite(r["history"])]
            if not part:
                continue
            values = {k: mean([r[k] for r in part]) for k in part[0] if k not in ("lag","step")}
            summary.append(dict(lag=lag, phase=phase, steps=len(part), **values))
    write(path.parent / "steps.csv", rows)
    write(path.parent / "summary.csv", summary)
    plot(path.parent / "refresh.svg", rows)
    return summary


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))

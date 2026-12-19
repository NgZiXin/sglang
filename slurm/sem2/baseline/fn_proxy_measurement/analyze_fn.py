"""Compare proxy rankings and risk at matched reuse rates."""
import csv
import sys
from pathlib import Path

import numpy as np


def ranks(x):
    _, index, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[index]


def corr(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return np.corrcoef(x, y)[0, 1]


def analyze(folder, steps=50):
    data = np.genfromtxt(folder / "steps.csv", names=True, delimiter=",")
    expected = [(i, n) for i in range(2, steps + 1) for n in range(1, 9)]
    if list(zip(data["step"], data["fn"])) != expected:
        raise ValueError("Incomplete or out-of-order measurements")
    if not all(np.isfinite(data[k]).all() for k in data.dtype.names):
        raise ValueError("Non-finite measurements. Check residual denominators.")

    rows = []
    print("Conditional probe vs guided reuse error (relative L1)")
    print("Fn   Pearson   Spearman   mean error in lowest half   worst in lowest half")
    for n in range(1, 9):
        group = data[data["fn"] == n]
        for branch in ("cond", "uncond"):
            x = group[branch + "_probe"]
            order = np.argsort(x, kind="stable")
            low = order[:len(x) // 2]
            targets = [branch + "_" + k for k in
                       ("whole", "tail", "hidden_error", "output_error")]
            for target in targets + ["cfg_change", "cfg_error"]:
                y = group[target]
                r, rho = corr(x, y), corr(ranks(x), ranks(y))
                worst = low[np.argmax(y[low])]
                rows.append(dict(fn=n, probe=branch, target=target, count=len(y),
                                 pearson=r, spearman=rho, mean=y.mean(),
                                 low_count=len(low), low_mean=y[low].mean(),
                                 low_max=y[worst], low_worst_step=int(group["step"][worst]),
                                 oracle_low_mean=np.sort(y)[:len(low)].mean()))
                if branch == "cond" and target == "cfg_error":
                    print(f"{n:2}   {r:7.3f}   {rho:8.3f}   {y[low].mean():12.3%}"
                          f"                 {y[worst]:9.3%}")
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return data


def plot(folder, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharey=True, layout="constrained")
    for n, ax in enumerate(axes.flat, 1):
        group = data[data["fn"] == n]
        x, y = group["cond_probe"], group["cfg_error"]
        points = ax.scatter(x, y, c=group["step"], cmap="viridis", s=25)
        ax.set_title(f"F{n}   Spearman = {corr(ranks(x), ranks(y)):.2f}")
        ax.grid(alpha=.2)
    fig.colorbar(points, ax=axes, label="Denoising step")
    fig.supxlabel("Conditional prefix residual change (relative L1)")
    fig.supylabel("Guided prediction error after reuse (relative L1)")
    fig.savefig(folder / "fn_proxy.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    plot(path, analyze(path))

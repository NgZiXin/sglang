"""Replot and verify the two CFG trajectories from a capture directory."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"self_attention": "#0072B2", "cross_attention": "#D55E00", "mlp": "#009E73"}
LABELS = ["Self-attention", "Cross-attention", "MLP"]
BRANCHES = ("conditional", "unconditional")


def plot(folder):
    steps = np.arange(2, int((folder / "num_steps.txt").read_text()) + 1)
    with (folder / "steps.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["branch"], int(r["step"]), r["component"]): r for r in rows}
    expected = {(b, t, c) for b in BRANCHES for t in steps for c in COLORS}
    if set(data) != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate CFG measurements")

    for branch in BRANCHES:
        def series(name, field):
            return np.array([float(data[branch, t, name][field]) for t in steps])

        has_cosine = "residual_cosine_similarity" in rows[0]
        heights = [3, 3, 2] + ([3] if has_cosine else [])
        fig, axes = plt.subplots(len(heights), 1, figsize=(11, 3 * len(heights)),
                                 sharex=True, height_ratios=heights, layout="constrained")
        line, bars, magnitude = axes[:3]
        pos = np.zeros(len(steps))
        neg = pos.copy()
        for (name, color), label in zip(COLORS.items(), LABELS):
            line.plot(steps, series(name, "mean_relative_l1"), ".-", lw=1.7,
                      color=color, label=label)
            share = series(name, "contribution_pct")
            bars.bar(steps, share, bottom=np.where(share >= 0, pos, neg), color=color)
            pos += np.maximum(share, 0)
            neg += np.minimum(share, 0)
        line.legend(ncol=3)
        line.set_ylabel("Mean relative L1")
        line.set_title(f"1   Change in component updates  /  {branch} CFG branch", loc="left")
        bars.set_title("2   Signed contribution to backbone residual change", loc="left")
        bars.set_ylabel("Contribution (%)")
        bars.axhline(0, color="#334155", lw=0.8)
        bars.axhline(100, color="#334155", ls="--", lw=0.9)
        magnitude.plot(steps, series("mlp", "residual_diff_l1"), ".-", color="#334155")
        magnitude.set_ylabel("Residual L1 change")
        if has_cosine:
            similarity = axes[-1]
            for (name, color), label in zip(COLORS.items(), LABELS):
                similarity.plot(steps, series(name, "mean_cosine_similarity"), ".-",
                                color=color, label=label)
            similarity.plot(steps, series("mlp", "residual_cosine_similarity"), "k.--",
                            label="Full residual")
            similarity.set_title("Adjacent-step similarity • component means and full residual", loc="left")
            similarity.set_ylabel("Cosine similarity")
            similarity.legend(ncol=4)
        axes[-1].set_xlabel("Denoising step (compared with the preceding step)")
        for ax in axes:
            ax.grid(axis="y", alpha=0.22)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        magnitude.set_xlim(1.3, steps[-1] + 0.7)
        magnitude.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        fig.savefig(folder / f"{branch}.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))

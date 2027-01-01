"""Plot computed tokens per step. Requires matplotlib.

python plot_active_tokens.py path/to/steps.csv
python plot_active_tokens.py path/to/experiment9 path/to/experiment10
"""

import argparse
import csv
import json
import math
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


def plot(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["step"]) for r in rows]
    fractions = [float(r["active_frac"]) for r in rows]
    if not steps or steps != list(range(1, len(rows) + 1)):
        raise ValueError(f"{path}: expected consecutive steps starting at 1")
    if not all(0 <= x <= 1 for x in fractions):
        raise ValueError(f"{path}: active_frac must be between 0 and 1")

    config = path.with_name("config.json")
    cfg = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    run = next((p.name for p in path.parents if p.name.startswith("experiment")), "")
    threshold = f"Threshold {cfg['tau']}" if "tau" in cfg else path.parent.name
    summary = f"Average computed per step  {math.fsum(fractions) / len(steps):.1%}"

    fig = Figure(figsize=(12, 5), layout="constrained")
    ax = fig.subplots()
    ax.set_title("Tokens computed per denoising step", loc="left", weight="bold", pad=32, fontsize=17)
    ax.text(0, 1.035, "   /   ".join(filter(None, [run, threshold, summary])),
            transform=ax.transAxes, color="#46566c")
    for label, color, condition in (
        ("Full", "#254b85", lambda x: x == 1),
        ("Partial", "#11988b", lambda x: 0 < x < 1),
        ("Skipped", "#bf541c", lambda x: x == 0),
    ):
        xs = [step for step, value in zip(steps, fractions) if condition(value)]
        if not xs:
            continue
        if label == "Skipped":
            ax.scatter(xs, [0] * len(xs), color=color, label=label, s=22, zorder=3)
        else:
            ax.bar(xs, [fractions[x - 1] for x in xs], color=color, label=label, width=0.78)
    ax.set(xlim=(0.3, len(steps) + 0.7), ylim=(-0.025, 1.04), xlabel="Denoising step")
    ax.set_yticks([i / 5 for i in range(6)])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=15, integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde4ec")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncols=3, frameon=False)
    output = path.with_name("active_tokens.png")
    fig.savefig(output, dpi=180)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="CSV files or run folders")
    for path in parser.parse_args().inputs:
        files = sorted(path.rglob("steps.csv")) if path.is_dir() else [path]
        if not files or not path.exists():
            parser.error(f"No steps.csv found at {path}")
        for file in files:
            plot(file)


if __name__ == "__main__":
    main()
